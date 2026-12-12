FROM vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
COPY lfm3-text.patch /opt/lfm3/lfm3-text.patch
RUN cd "$(python3 -c 'import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \
 && patch -p1 --no-backup-if-mismatch < /opt/lfm3/lfm3-text.patch \
 && cd / && python3 -c "from vllm import ModelRegistry; assert 'Lfm3ForCausalLM' in ModelRegistry.get_supported_archs(); \
from vllm.transformers_utils.config import _CONFIG_REGISTRY; assert 'lfm3' in _CONFIG_REGISTRY; \
import vllm.model_executor.models.lfm3; print('lfm3 backport ok')"
ENV TORCH_CUDA_ARCH_LIST="12.1a" FLASHINFER_CUDA_ARCH_LIST="12.1a"
ENTRYPOINT ["vllm", "serve"]
