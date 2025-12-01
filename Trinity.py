import torch
import triton
import triton.language as tl

def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    x_max = x.max(dim=1)[0]
    safe_x = x - x_max[:, None]
    numerator = torch.exp(safe_x)
    denominator = numerator.sum(dim=1)[:, None]
    out = numerator / denominator[:,None]
    return out

@triton.jit
def kernel(
    out_ptr,
    stride_out,
    input_ptr,
    stride_input,
    num_cols,
    block_size: tl.constexpr,
):
    row_index = tl.program_id(0)

    row_start_ptr = input_ptr + (row_index * stride_input)
    offsets = tl.arange(0, block_size)
    input_pointers = row_start_ptr + offsets

    row_mask = offsets < num_cols

    # move to SRAM
    row = tl.load(input_pointers, mask= row_mask, other = float("-inf")) 

    # softmax
    safe_row = row - tl.max(row, axis=0)
    numerator = tl.exp(safe_row)
    denominator = tl.sum(numerator, axis=0)
    out = numerator / denominator

    # write HBM
    out_ptr += (row_index * stride_out)
    out_ptrs = out_ptr + offsets

    tl.store(out_ptrs, out, mask=row_mask)



def softmax(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    assert x.dim() == 2, f"Expected 2D tensor, got {x.dim()}D tensor"
    block_size = triton.next_power_of_2(cols)
    num_warps = 4

    if block_size > 2047:
        num_warps = 8

    if block_size > 4095:
        num_warps = 16

    grid = (rows,)

    #allocate buffer
    sm_out = torch.empty_like(x)

    kernel[grid](
        sm_out,
        sm_out.stride(0),
        x,
        x.stride(0),
        cols,
        block_size = block_size,
        num_warps = num_warps
    )

    return sm_out


sample = torch.tensor([[1,2,3,4,5], [5,4,3,2,1]], dtype=torch.float32, device="cuda")
ref_out = torch.softmax(sample, dim=1)

out = naive_softmax(sample)

triton_out = softmax(sample)

print(triton_out)

