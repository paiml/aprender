module

public import ProvableContracts.Defs.Image

@[expose] public section

/-!
# Conv2D — Output Size

Proves the fundamental output dimension formula:
  output_size = input_size - kernel_size + 1
-/

namespace ProvableContracts.Image

-- Status: proved
/-- Convolution output size is positive when kernel fits. -/
theorem conv2d_output_positive {input_size kernel_size : ℕ}
    (_h : kernel_size ≤ input_size) (_hk : 0 < kernel_size) :
    0 < conv2d_output_size input_size kernel_size := by
  unfold conv2d_output_size
  omega

#check @conv2d_output_positive

end ProvableContracts.Image
