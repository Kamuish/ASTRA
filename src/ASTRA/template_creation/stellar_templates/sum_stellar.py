from __future__ import annotations

import time
import traceback
from multiprocessing import Process, Queue
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np

from ASTRA import astra_logger as logger
from ASTRA.base_models.Frame import Frame
from ASTRA.status.flags import INTERNAL_ERROR, MISSING_DATA
from ASTRA.status.Mask_class import Mask
from ASTRA.utils import choices, custom_exceptions
from ASTRA.utils.concurrent_tools.close_interfaces import close_buffers, kill_workers
from ASTRA.utils.concurrent_tools.open_buffers import open_buffer
from ASTRA.utils.create_spectral_blocks import build_blocks
from ASTRA.utils.custom_exceptions import (
    BadOrderError,
    BadTemplateError,
    InvalidConfiguration,
)
from ASTRA.utils.parameter_validators import (
    BooleanValue,
    Positive_Value_Constraint,
    ValueFromDtype,
    ValueFromIterable,
    ValueInInterval,
)
from ASTRA.utils.shift_spectra import remove_RVshift
from ASTRA.utils.units import convert_data, kilometer_second
from ASTRA.utils.UserConfigs import (
    DefaultValues,
    UserParam,
)

from .Stellar_Template import StellarTemplate

if TYPE_CHECKING:
    from ASTRA.base_models.Frame import Frame
    from ASTRA.data_objects.DataClass import DataClass


class SumStellar(StellarTemplate):
    """Typical stellar template, constructed by shifting all observations to a common rest frame.

    (i.e. by removing their stellar RVs) and computing a mean of all observations. Uncertainties can be
    propagated either through an analytical formula or by interpolating the original uncertainties of each
    observation.

    *Note:* Check the **User parameters** of the parent classes for further customization options of this class

    """

    method_name = choices.STELLAR_CREATION_MODE.Sum.value

    _default_params = StellarTemplate._default_params + DefaultValues(
        ALIGNEMENT_RV_SOURCE=UserParam(
            "DRS", constraint=ValueFromIterable(["DRS", "SBART"])
        ),
        FLUX_threshold_for_template=UserParam(
            default_value=1,
            constraint=Positive_Value_Constraint,
            description="Flux threshold for masking the spectral template. Set to one to avoid possible numerical"
            " issues with near-zero values",
        ),
        ENSURE_COMMON_WAVELENGTHS=UserParam(
            default_value=True,
            constraint=BooleanValue,
            description="If True (default) only keep pixels that are informed by all spectra in use. If False, "
            "use everything available. This will mean that the final SNR will not have a consistent SNR across"
            "wavelengths",
        ),
    )

    def __init__(
        self, subInst: str, user_configs: Optional[Dict] = None, loaded: bool = False
    ):
        super().__init__(subInst=subInst, user_configs=user_configs, loaded=loaded)

        if not loaded:
            if self._internal_configs["MEMORY_SAVE_MODE"]:
                logger.warning(
                    "Stellar template creation will save RAM usage. This will result in multiple open/close "
                    "operations across the entire SBART pipeline! ",
                )

            self._found_error = False

    def _run_template_construction(
        self,
        dataClass: DataClass,
        conditions,
        reference_frame,
    ) -> None:
        """Create the stellar template."""
        # removal may change the first common wavelength; make sure

        instrument_information = dataClass.get_instrument_information()

        epoch_shape = instrument_information["array_size"]

        if self._internal_configs["OVERSAMPLE_TEMPLATE"] > 1:
            logger.warning("Oversampling template wavelengths")
            epoch_shape = (
                epoch_shape[0],
                epoch_shape[1] * self._internal_configs["OVERSAMPLE_TEMPLATE"],
            )

        # Create arrays of zeros in order to open in shared memory and change their values!
        self.spectra = np.zeros(epoch_shape)
        self.rejection_array = np.zeros((len(self.frameIDs_to_use), epoch_shape[0]))

        self.wavelengths = np.zeros(epoch_shape)
        self.uncertainties = np.zeros(epoch_shape)
        self.spectral_mask = None

        try:
            self.package_pool = Queue()
            self.output_pool = Queue()

            self.launch_parallel(dataClass, reference_frame=reference_frame)
            self.evaluate_bad_orders()
            self._finish_template_creation()

        except Exception as e:
            logger.opt(exception=True).critical(
                "Stellar template creation failed due to: {}", e
            )
        finally:
            logger.info("Closing shared memory interfaces of the Stellar template")
            self.cleanup_shared_memory()

    def launch_parallel(self, dataClass: DataClass, reference_frame: None | Frame):
        """Launch parallel computation of the stellar template.

        Raises:
            BadTemplateError: The worker dies and computation is halted.

        """
        inst_info = dataClass.get_instrument_information()
        N_orders = inst_info["array_size"][0]

        if reference_frame is not None:
            logger.warning(
                "Using reference frame as the basis for wavelength grid of template"
            )
            chosen_epochID = reference_frame.frameID
            self._reference_filepath = reference_frame.fname
            self._reference_frameID = chosen_epochID

            wave_reference, _, _, _ = reference_frame.get_data_from_full_spectrum()

            self.wavelengths = remove_RVshift(
                wave_reference,
                stellar_RV=convert_data(
                    reference_frame.get_KW_value(self.RV_keyword),
                    new_units=kilometer_second,
                    as_value=True,
                ),
            )

        else:
            epoch_BERVs = dataClass.collect_RV_information(
                KW="BERV",
                subInst=self._associated_subInst,
                frameIDs=self.frameIDs_to_use,
                units=kilometer_second,
                as_value=True,
                include_invalid=False,
            )

            for selected_ID in np.argsort(epoch_BERVs):
                chosen_epochID = self.frameIDs_to_use[selected_ID]
                try:
                    wave_reference, _, _, _ = dataClass.get_frame_arrays_by_ID(chosen_epochID)
                    self._reference_frameID = chosen_epochID
                    self._reference_filepath = dataClass.get_filename_from_frameID(
                        self._reference_frameID
                    )
                    wavelengths = remove_RVshift(
                        wave_reference,
                        stellar_RV=convert_data(
                            self.sourceRVs[selected_ID],
                            new_units=kilometer_second,
                            as_value=True,
                        ),
                    )
                    break 
                except custom_exceptions.FrameError as e:
                    logger.warning(f"Rejected {chosen_epochID} due to {e}, moving to next")
                    continue 
            else:
                raise custom_exceptions.BadTemplateError("Couldn't select a valid reference")


            logger.info(
                "Using observation from {} as a basis for stellar template construction",
                dataClass.get_frame_by_ID(chosen_epochID),
            )

        for order_index, wave_order in enumerate(wavelengths):
            if self._internal_configs["OVERSAMPLE_TEMPLATE"] > 1:
                new_wave = np.linspace(
                    wave_order[0],
                    wave_order[-1],
                    wavelengths.shape[1]
                    * self._internal_configs["OVERSAMPLE_TEMPLATE"],
                )
                self.wavelengths[order_index] = new_wave
            else:
                self.wavelengths[order_index] = wavelengths[order_index]

        logger.info("Using frameIDs: {}", self.frameIDs_to_use)
        kwargs = {
            "valid_epochIDs": self.frameIDs_to_use,
            "chosen_epochID": chosen_epochID,
            "subInst": self._associated_subInst,
            "N_orders": N_orders,
            "dataClass": dataClass,
            # construct map between the actual frames and the RVs. Done like this to allow being over-riden easily
            "frame_RV_map": dict(zip(self.frameIDs_to_use, self.sourceRVs)),
        }

        logger.info("Launching {} workers!", self._internal_configs["NUMBER_WORKERS"])

        # TODO: Avoid error ir we launch this after the template is already in shared memory!
        shr_wave, shr_tmp, shr_uncert, shr_counts = self.convert_to_shared_mem()
        buffers = self.shm

        for _ in range(self._internal_configs["NUMBER_WORKERS"]):
            p = Process(
                target=self.perform_calculations,
                args=(self.package_pool, self.output_pool, buffers),
                kwargs=kwargs,
            )
            p.start()

        RunTimeRejections = []

        start_time = time.time()
        for frameID in self.frameIDs_to_use:
            # to avoid multiple processes opening the arrays at the same time, we open it beforehand
            try:
                _ = dataClass.load_frame_by_ID(frameID)
            except custom_exceptions.FrameError:
                logger.warning("Run Time rejection of frameID = {}", frameID)
                RunTimeRejections.append(frameID)
                continue

            self.used_fpaths.append(
                dataClass.get_filename_from_frameID(frameID, full_path=True)
            )

            total_number_packages = 0
            for order in range(N_orders):
                self.package_pool.put((frameID, order))
                total_number_packages += 1
            received = 0

            while received != total_number_packages:
                comm_out = self.output_pool.get()
                if not isinstance(comm_out, tuple) and not np.isfinite(comm_out):
                    logger.critical("non finite output")
                    kill_workers(
                        [], self.package_pool, self._internal_configs["NUMBER_WORKERS"]
                    )
                    self._found_error = True
                    msg = "Template creation failed"
                    raise BadTemplateError(msg)

                frameID, order, rejection = comm_out
                self.rejection_array[self.frameIDs_to_use.index(frameID), order] = (
                    rejection
                )
                received += 1

            if self._internal_configs["MEMORY_SAVE_MODE"]:
                _ = dataClass.close_frame_by_ID(frameID)

        # account for possible Frame Rejections after opening the fits data units
        valid_inds = []
        for frameID in self.frameIDs_to_use:
            if frameID not in RunTimeRejections:
                valid_inds.append(self.frameIDs_to_use.index(frameID))
        self.rejection_array = self.rejection_array[valid_inds]

        for frameID in RunTimeRejections:
            self.frameIDs_to_use.remove(frameID)

        logger.info("Updating template mask")

        self.spectra = shr_tmp[:] / len(self.frameIDs_to_use)

        new_mask = np.zeros(self.spectra.shape, dtype=bool)

        if self._internal_configs["ENSURE_COMMON_WAVELENGTHS"]:
            new_mask[np.where(shr_counts != len(self.frameIDs_to_use))] = True
        new_mask[
            np.where(
                self.spectra < self._internal_configs["FLUX_threshold_for_template"]
            )
        ] = True

        logger.debug("Ensuring increasing wavelenghs in the stellar template")
        # ENsure that we always have increasing wavelengths
        # By construction, the wavelength solution of the template is the "un-masked" wavelengths of the chosen frame
        # When opening the frames we search for non-increasing wavelengths. However, that "mask" is not translated into the
        # actual wavelength solution of the template. The goal of this is to reject those regions (this does not have any
        # impact on the non-affected regions).
        diffs = np.where(np.diff(self.wavelengths, axis=1) < 0)
        if diffs[0].size > 0:
            new_mask[diffs] = True

        self.spectral_mask = Mask(new_mask, mask_type="binary")
        # error propagation for the mean
        self.uncertainties = np.sqrt(shr_uncert[:]) / len(self.frameIDs_to_use)
        logger.info(f"Construction of stellar template took {time.time() - start_time}")

    def add_new_frame_to_template(self, frame: Frame):
        """Add an individual frame to template."""
        super().add_new_frame_to_template(frame)

        if not frame.is_valid:
            logger.critical(
                "Injected frame does not pass the SBART-defined QC flags, template will not be updated"
            )
            return

        self.spectra *= len(self.used_fpaths)
        self.uncertainties *= len(self.used_fpaths)
        self.uncertainties **= 2
        self.used_fpaths.append(frame.file_path)

        for order in range(frame.N_orders):
            if order in self.bad_orders:
                # no need to handle the orders that are marked as "bad" in the original template
                continue

            try:
                (
                    wavelengths,
                    s2d_data,
                    s2d_uncerts,
                    s2d_mask,
                ) = frame.get_data_from_spectral_order(order)
            except BadOrderError:
                self.spectral_mask.add_indexes_to_mask_order(
                    order=order,
                    indexes=np.ones(self.template[order], dtype=bool),
                    mask_type=MISSING_DATA,
                )
                logger.critical(
                    "New frame has an invalid order, completely rejecting spectral order from template"
                )
                continue

            current_epochRV = convert_data(
                frame.get_KW_value("DRS_RV"), new_units=kilometer_second, as_value=True
            )

            wavelengths_to_interpolate = np.zeros(wavelengths.shape, dtype=bool)

            # until now the mask has ones in the regions to remove
            blocks = build_blocks(np.where(~s2d_mask))

            for block in blocks:
                start = remove_RVshift(wavelengths[block[0]], current_epochRV)
                end = remove_RVshift(wavelengths[block[-1]], current_epochRV)
                interpolation_indexes = np.where(
                    np.logical_and(
                        self.wavelengths[order] >= start,
                        self.wavelengths[order] <= end,
                    ),
                )
                wavelengths_to_interpolate[interpolation_indexes] = True

            int_ord, int_err = frame.interpolate_spectrum_to_wavelength(
                order=order,
                new_wavelengths=self.wavelengths[order][wavelengths_to_interpolate],
                shift_RV_by=current_epochRV,
                RV_shift_mode="remove",
                include_invalid=False,
            )

            self.spectra[order][wavelengths_to_interpolate] += int_ord
            self.uncertainties[order][wavelengths_to_interpolate] += int_err**2

            # reject non-interpolated points
            self.spectral_mask.add_indexes_to_mask_order(
                order=order,
                indexes=np.where(wavelengths_to_interpolate == False),
                mask_type=MISSING_DATA,
            )

            # reject low-flux points
            self.spectral_mask.add_indexes_to_mask_order(
                order=order,
                indexes=np.where(
                    self.spectra[order]
                    < self._internal_configs["FLUX_threshold_for_template"]
                ),
                mask_type=MISSING_DATA,
            )

        self.uncertainties = np.sqrt(self.uncertainties) / len(self.used_fpaths)
        self.spectra /= len(self.used_fpaths)

    def perform_calculations(self, in_queue, out_queue, buffer_info, **kwargs):
        """Compute the stellar template from the input S2D data.

        Accesses the data from shared memory arrays!
        """
        DataClassProxy: DataClass = kwargs["dataClass"]
        frame_RV_map = kwargs["frame_RV_map"]

        shared_buffers = []
        (
            stellar_template,
            stellar_template_errors,
            stellar_template_wavelengths,
            counts,
            shared_buffers,
        ) = open_buffer(buffer_info, open_type="template", buffers=shared_buffers)

        pixels_in_order = stellar_template[0].size
        try:
            while True:
                data_in = in_queue.get()
                continue_computation = True
                if not isinstance(data_in, (list, tuple)):
                    if not np.isfinite(data_in):
                        return None
                    logger.critical("Wrong data format in the communication queue")
                    raise InvalidConfiguration

                frameID, order = data_in

                try:
                    (
                        wavelengths,
                        s2d_data,
                        s2d_uncerts,
                        s2d_mask,
                    ) = DataClassProxy.get_frame_OBS_order(frameID, order)
                except BadOrderError:
                    continue_computation = False

                if continue_computation:
                    current_epochRV = convert_data(
                        frame_RV_map[frameID], new_units=kilometer_second, as_value=True
                    )

                    wavelengths_to_interpolate = np.zeros(
                        stellar_template_wavelengths[order].shape, dtype=bool
                    )

                    # until now the mask has ones in the regions to remove
                    blocks = build_blocks(np.where(~s2d_mask))

                    for block in blocks:
                        start = remove_RVshift(wavelengths[block[0]], current_epochRV)
                        end = remove_RVshift(wavelengths[block[-1]], current_epochRV)
                        interpolation_indexes = np.where(
                            np.logical_and(
                                stellar_template_wavelengths[order] >= start,
                                stellar_template_wavelengths[order] <= end,
                            ),
                        )
                        wavelengths_to_interpolate[interpolation_indexes] = True

                    template_indices = wavelengths_to_interpolate

                    try:
                        interp_ord, interp_err = DataClassProxy.interpolate_frame_order(
                            frameID=frameID,
                            order=order,
                            new_wavelengths=stellar_template_wavelengths[order][
                                template_indices
                            ],
                            shift_RV_by=current_epochRV,
                            RV_shift_mode="remove",
                            include_invalid=False,
                        )

                    except Exception as e:
                        logger.critical("Interpolation failed due to: {}", e)
                        raise e

                    stellar_template[order][wavelengths_to_interpolate] += interp_ord
                    stellar_template_errors[order][wavelengths_to_interpolate] += (
                        interp_err**2
                    )
                    a = counts[order]
                    a[wavelengths_to_interpolate] = a[wavelengths_to_interpolate] + 1
                    counts[order] = a

                    valid_pixels = np.sum(wavelengths_to_interpolate)
                else:
                    valid_pixels = 0
                out_queue.put(
                    (frameID, order, (pixels_in_order - valid_pixels) / pixels_in_order)
                )
        except Exception as e:
            # TODO: fix the procedure for when the workers die

            print(traceback.print_tb(e.__traceback__))
            close_buffers(shared_buffers)

            out_queue.put(np.inf)
            print(f"Template creation dead due to {e}, in order {order}")
            return INTERNAL_ERROR
