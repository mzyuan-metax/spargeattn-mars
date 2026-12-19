// SpargeAttention-Mars kernel instantiations: INT8-QK + FP16-PV block-sparse
// forward (the single shipped binding).
#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "../sparge_attn_cuda.h"
#include "../sparge_fwd_kernel.h"

namespace sparge_attn {

void run_sparge_fwd_int8_fp16(const SpargeFwdParams& params, cudaStream_t stream, bool is_causal) {
    if (is_causal) {
        run_sparge_qk_fwd_kernel<true>(params, stream);
    } else {
        run_sparge_qk_fwd_kernel<false>(params, stream);
    }
}

} // namespace sparge_attn