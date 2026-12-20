use super::super::sys::{CUDA_ERROR_NOT_INITIALIZED, CUDA_ERROR_NO_DEVICE, CUDA_SUCCESS};
use super::map_cu_init_result;
use crate::GpuError;

#[test]
fn map_cu_init_result_maps_success_no_device_and_driver_error() {
    assert!(map_cu_init_result(CUDA_SUCCESS).is_ok());

    let no_dev = map_cu_init_result(CUDA_ERROR_NO_DEVICE).expect_err("NO_DEVICE must be Err");
    assert!(
        matches!(no_dev, GpuError::CudaNotAvailable(ref m) if m.contains("CUDA_ERROR_NO_DEVICE")),
        "expected CudaNotAvailable, got {no_dev:?}"
    );

    let init_err =
        map_cu_init_result(CUDA_ERROR_NOT_INITIALIZED).expect_err("other error must be DeviceInit");
    assert!(
        matches!(init_err, GpuError::DeviceInit(ref m) if m.contains("code 3")),
        "expected DeviceInit(code 3), got {init_err:?}"
    );
}
