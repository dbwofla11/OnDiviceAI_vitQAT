# Food-101 ViT 실험 1-1 / 1-2

실험별 진입점은 [폴더 구조와 실험 대응표](experiment-folder-structure.md)를 따른다.
A1은 FP32, A2는 QAT-only, A3는 QAT checkpoint의 추론 CLS pruning,
A4는 CLS pruning+QAT, B1은 Cropr+Linear QAT(LSQ/LSQ+), B2는 Cropr+QAT다.
A3 CLS pruning에는 query checkpoint가 필요 없다.

기본 모델은 `vit_tiny_patch16_224`, 101 classes, CLS pooling이다.
기본은 scratch이며 새 학습에 `--pretrained`를 주면 해당 실험의 `model.py`가 사전학습 가중치를 불러온다.

저장소 루트에서 Conda 환경을 생성하고 활성화한다.

```powershell
conda env create -f environment.yml
conda activate vitqat
python -m pytest tests A3/tests A4/tests B1/tests B2/tests -q
```

`environment.yml`과 `requirements.txt`는 Python 3.10, PyTorch 2.3.0+cu121,
torchvision 0.18.0+cu121, timm 1.0.3, NumPy 1.26.4를 지정한다.
CUDA 12.1 runtime은 PyTorch wheel에 포함되며 NVIDIA GPU driver가 필요하다.
[공식 PyTorch 버전별 설치 안내](https://pytorch.org/get-started/previous-versions/)의 조합을 사용한다.
이미 생성한 환경에서는 `conda activate vitqat`만 실행한다.
활성화 없이 실행하려면 `conda run --no-capture-output -n vitqat python -m A2.train ...`을 사용한다.

```powershell
python -m A1.train --mode fp32 --data-root data --download --output runs/1-1_fp32 --device cuda
python -m A2.train --mode qat --weight-bits 2 --activation-bits 2 --data-root data --output runs/1-2_w2a2 --device cuda
python -m A2.train --mode qat --weight-bits 4 --activation-bits 8 --data-root data --output runs/1-2_w4a8 --device cuda
python -m B1.train --cropr-pruning-rate 8 --weight-bits 2 --activation-bits 2 --data-root data --output runs/cropr_linear_qat_w2a2 --device cuda
python -m B2.train --mode qat --use-cropr --weight-bits 2 --activation-bits 2 --data-root data --output runs/cropr_w2a2 --device cuda
```

`--weight-bits`, `--activation-bits`는 독립적으로 2/3/4/8을 지원한다. FP32 mode는 항상 W32A32이다.
Food-101 파일은 `data/food-101/{images,meta}`에서 읽는다. `--download`는 명시했을 때만 다운로드한다.

`--model vit_tiny_patch16_224`가 기본 모델이며, `--model vit_small_patch16_224`처럼
표준 timm ViT 아키텍처를 지정할 수 있다. `--experiment`는 결과에 저장할 자유로운 실험명이다.
생략하면 Cropr off에서는 FP32=`1-1`, QAT=`1-2`, Cropr on에서는 B1=`cropr_linear_qat`, B2=`cropr_qat`로 기록한다.
실험명은 모델 동작을 바꾸지 않는다.
기존 `vitqat.train` 명령은 실행 조건에 맞는 실험별 진입점으로 교체한다.

## 사전학습 백본 로더

Python에서 [공통 로더](../utils/pretrained.py)에 timm 모델 이름과 가중치 태그를 전달한다.
아래는 회의에서 선택한 EVA02 모델의 로딩 예시다.

```python
from utils.pretrained import load_pretrained_backbone

model = load_pretrained_backbone(
    "eva02_base_patch14_448",
    weights="mim_in22k_ft_in22k_in1k",
)
```

EVA02 예시는 모델의 기본 입력 크기인 448×448을 사용한다. 분류 클래스 수는 Food-101에 맞춰
101이 기본이며, `num_classes`나 모델별 옵션(예를 들어 `img_size`, `drop_path_rate`)을 전달할 수 있다.
[EVA02 모델 카드](https://huggingface.co/timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k)

다른 모델이나 사전학습 세트를 비교하려면 모델 이름 또는 `weights`를 바꾼다.
태그를 생략하면 timm이 해당 모델의 기본 가중치를 사용한다. 등록된 가중치는 첫 실행에
다운로드하고 캐시한다. 로컬 사전학습 파일은 `weights_path`로 지정하며, 모델과 호환되는
PyTorch state dict 또는 safetensors 파일을 사용한다. Scratch는 `pretrained=False`로 초기화한다.
[timm 모델 API](https://huggingface.co/docs/timm/reference/models)

```python
model = load_pretrained_backbone("vit_tiny_patch16_224", weights_path="weights/vit_tiny.safetensors")
scratch = load_pretrained_backbone("vit_tiny_patch16_224", pretrained=False)
```

## 실험별 폴더와 공통 모듈

실험 진입점과 전용 로직은 `A1/`~`A4/`, `B1/`, `B2/`에 둔다.
모델·QAT·loss·optimizer·추론 정책은 각 실험 폴더에 두고, 데이터·checkpoint·반복 실행 같은 기반 기능은 `utils/`에 둔다.
A3/A4는 각각 자체 `pruning/`을 관리한다. 양자화도 각 QAT 실험의 `quantization.py`(B1은 `quantizers.py`, `modules.py`)에 둔다.
전체 파일 배치와 이전 import 경로는 [실험 폴더 구조](experiment-folder-structure.md)에 정리했다.

공통 `utils.runner.run()`은 실험의 `build_model`, `optimizer_factory`, `train_epoch_fn`,
`evaluate_fn`, `measure_model`을 필수로 받는다. `data_factory`도 교체할 수 있다.
실험 전용 모델 조합은 각 실험 진입점에서 전달하며 공통 모듈은 실험 폴더를 import하지 않는다.

`cropr/`의 원본 파일은 수정하지 않는다. `cropr_adapter.py`에서 기존
`cropr.cls.vision_transformer.VisionTransformer`를 생성할 때 원본의 `use_cropr` 설정을 전달한다.
timm에서 만든 scratch backbone의 초기 파라미터를 가져와 Cropr on/off의 backbone 초기값을 맞춘다.
Cropr on/off 모두 원본의 forward/pruning/LLF 경로를 사용하고, 선택된 모델에 QAT를 적용한다.
원본의 스크립트용 import는 adapter에서 런타임 package alias로 연결한다.
QAT 전용 CrossAttention subclass는 `quantization.py`(B1은 `modules.py`)에 두며 원본 scorer를 수정하지 않는다.
원본 transformer block과 호환되는 표준 ViT 아키텍처(Tiny/Small 등의 MLP ratio 4, qkv bias 사용)를 지원한다.
`measure_vit()`는 실제 block 입력과 pruner 출력을 관측하여 토큰 수와 연산량을 계산한다.
기존 공통 기능의 테스트는 `tests/`에 유지한다. 독립 실험의 테스트는 `<실험 ID>/tests/`에 추가한다.
학습 실행 조건만 바꿀 때는 공통 코드를 수정하지 않고 옵션을 사용한다.

## Cropr 옵션

| 옵션 | 기본값 / 의미 |
|---|---|
| `--use-cropr` / `--no-use-cropr` | B1/B2에서 on, A1/A2/A4에서 off. B1만 `--no-use-cropr`(Linear QAT-only ablation)를 허용하고 다른 진입점은 조건과 다른 값을 거부 |
| `--cropr-pruning-rate` | 8. 각 Cropr가 제거하는 token 수 |
| `--cropr-llf` / `--no-cropr-llf` | 기본 off. LLF on이면 마지막 block 앞에서 제거한 token 복원 |
| `--qat-scope all` (B2) | 기본값. ViT 및 Cropr의 Linear, learnable queries, Q/K/V/probability 양자화 |
| `--qat-scope backbone` (B2) | ViT만 QAT 적용, Cropr 모듈은 FP32 |
| `--aux-loss-weight` | 기본 1.0. 각 Cropr 보조 head loss의 계수 |

기존 Cropr의 schedule을 유지하여 첫 모듈은 `pruning_rate + 1`개를 제거한다.
따라서 rate=0도 첫 모듈에서 한 token을 제거한다. Pruning 없는 기준선은 Cropr를 끈다.
224 입력, 12 blocks, rate=8이면 LLF off에서 11개 모듈이 89개 patch token을 제거한다.
LLF on에서는 10개 모듈이 81개를 제거한 후 마지막 block에 전체 token을 복원한다.
입력을 줄일 때는 rate도 낮춰야 하며, 모든 token이 제거되는 설정은 오류로 처리한다.

학습 loss는 `main CE + aux_loss_weight * sum(aux CE)`로 원본의 보조 head 학습을 유지한다.
Top-k 선택 자체는 미분되지 않으므로 learnable queries의 학습에는 보조 loss가 필요하다.
평가에서는 원본 `forward_scorer` 경로를 사용하여 보조 head를 실행하지 않는다.
B2의 QAT scope=all과 B1에서는 학습/평가 scorer가 query/key quantizer를 공유한다.
Cropr의 query 수와 head 수는 각 1개이며, q/k/v projection은 원본 기본값인 Identity를 사용한다.

## CLS attention token pruning 옵션

학습 모듈 없이 CLS가 각 패치에 주는 attention(head 평균)의 Top-K로 token을 고르는 A3 pruning을
`A4.train`에서 학습·추론 공동 pruning을 사용한다. 위치·제거 개수·LLF는 Cropr 스케줄을 따른다. 상세는 [library-api.md](library-api.md).

| 옵션 | 기본값 / 의미 |
|---|---|
| `--cls-pruning train` | 학습만 pruning, 검증/평가는 전체 token |
| `--cls-pruning inference` | 학습은 전체 token, 검증/평가만 pruning (best 선택도 pruned 기준) |
| `--cls-pruning train_and_inference` | 학습·검증·평가 모두 pruning (QAT와 pruning 동시 적용) |
| `--cls-pruning-rate` | 16. 첫 단계는 +1개 제거, LLF 항상 켜짐 |

생략하면 꺼진다. `--use-cropr`와 함께 쓸 수 없다. 결과에 `cls_pruning`, `cls_pruning_rate`가 기록된다.
pruning 모듈은 학습 파라미터가 없어 같은 seed에서 QAT only와 초기값이 같고, weight decay 그룹도 같다.
QAT only 추론 시 pruning 평가(실험 1-c)는 이 옵션이 아니라 `python -m A3.eval_pruning`을 쓴다.

```powershell
python -m A4.train --mode qat --cls-pruning train_and_inference --model vit_small_patch16_224 --data-root data --output runs/1-d_w2a2 --device cuda --experiment 1-d
```

## 공통 학습 조건

기본값은 입력 224, 300 epochs, warmup 20 epochs, batch 128, accumulation 1, AdamW,
LR 5e-4, cosine decay, min LR 1e-6, weight decay 0.05, label smoothing 0.1,
drop path 0.1, gradient clip norm 1.0이다. LR은 실제 지정값이며 batch size에 자동 비례하지 않는다.
초기 scratch 비교를 위한 설정이며 수렴이 확인된 최적 recipe라는 의미는 아니다.
AMP와 TF32를 사용하지 않는다. Layer-wise LR decay도 사용하지 않는다.

학습 전처리는 RandomResizedCrop, horizontal flip, RandAugment, ImageNet normalization이다.
평가는 Resize(256/224 배율), CenterCrop, 같은 normalization을 사용한다.

### 선택형 데이터 증강

`--mixup`, `--cutmix`, `--random-erasing`, `--crop-min-scale` 옵션으로 train 증강을 추가할 수 있다.
기본값은 모두 꺼짐이라 옵션을 주지 않으면 위의 기본 전처리와 같다.
**비교 실험(FP32/QAT/Cropr)은 모두 같은 증강 설정을 써야 하고**, 증강을 켜면 `train_loss`를 끈 실험과 비교할 수 없다.
옵션 설명, 값 가이드, 확인 방법은 [augmentation.md](augmentation.md)를 참고한다.

동일한 seed에서 FP32/QAT 모델의 모든 학습 파라미터 초기값이 일치한다.

Food-101 공식 train 75,750장을 `--seed 42 --val-fraction 0.1` 기준 클래스별로
train 68,175 / validation 7,575장으로 분리한다. 공식 test 25,250장은 epoch별 모델 선택에
사용하지 않고 best validation 모델의 최종 평가에만 사용한다. `split.json`에 정확한 인덱스와 hash를 저장한다.
서로 다른 정밀도 비교 시 seed와 학습 조건을 유지한다. 필요하면 여러 seed를 별도 output에서 반복한다.

## QAT 정의

A2/A3/A4/B2는 PyTorch FakeQuantize의 uniform affine(비대칭) quantization을 사용한다.
`q = clamp(round(x/scale) + zero_point, 0, 2**bits-1)`, `x_hat = (q-zero_point)*scale`.
학습 가능한 FP32 master weight에 fake quantization을 적용하고 STE로 gradient를 전달한다.
이는 실제 INT2/INT4 kernel이나 모델 배포 형식의 구현은 아니다.

| 대상 | 적용 방식 |
|---|---|
| 모든 Linear: QKV, attention projection, MLP, classifier | weight는 output channel별, 입력/출력 activation은 tensor별 quantization |
| Patch embedding Conv2d | 같은 weight/activation quantization |
| Attention Q/K/V 및 Softmax 이후 probability | tensor별 activation quantization |
| Cropr (`--qat-scope all`) | learnable queries weight quantization, Q/K/V/probability 및 Linear quantization. Query tensor `[1, M, D]`의 axis 0을 기준으로 quantize |
| LayerNorm, Softmax, GELU, residual add, bias, CLS/position embedding | FP32 |

Weight observer는 매 학습 forward에서 min/max를 갱신하고, activation observer는 EMA(0.01)를 사용한다.
처음부터 QAT를 켜며 별도 FP32 pretraining은 하지 않는다. 평가에서는 모든 observer를 정지한다.
`--freeze-observers-epoch N`을 지정하면 0부터 센 N번째 epoch부터 weight/activation observer를 모두 고정한다.
기본값 -1은 학습 내내 갱신한다. 정밀도와 observer 상태는 checkpoint에 저장된다.
FP32와 QAT 모두 명시적 attention matmul을 사용한다.

B1은 observer 대신 LSQ 계열의 학습 가능한 step size를 사용하는 Linear QAT다.
- transformer block의 Linear는 `W{weight-bits}A{activation-bits}`로 양자화한다.
- patch embedding, classifier head, Cropr scorer는 8bit로 양자화한다.
- attention QK^T/AV 행렬곱은 FP32로 둔다.
- weight는 출력 채널별 대칭 LSQ다(`[-2^(b-1), 2^(b-1)-1]`, zero point 0). 초기화는 기본 LSQ+이며, LSQ 또는 StatsQ를 고를 수 있다.
- activation은 tensor별 LSQ+다(`clamp(round((x-β)/s), 0, 2^b-1)·s+β`, 비대칭, 학습 가능한 offset β). `--activation-quantizer lsq`를 주면 대칭 LSQ를 쓴다.
- 자세한 내용은 [B1/README.md](../B1/README.md)를 참고한다.

**학습과 추론의 양자화 방식은 모든 QAT 실험에서 같다.**
- 추론은 학습한 quantizer 객체를 그대로 사용하고 observer만 고정한다. 대칭/비대칭 grid가 바뀌지 않는다.
- A2/A3/A4/B2는 학습·추론 모두 비대칭(affine)이다. B1은 학습·추론 모두 같은 LSQ/LSQ+ grid를 쓴다.
- 정수 실행 측정(TensorRT)도 같은 grid를 쓴다. activation을 대칭 INT8로 재매핑하던 예전 export 경로는 제거했고, `utils/int8.py`가 offset을 FP32 보정으로 옮겨 grid를 유지한다.
- `tests/test_quantization_consistency.py`가 보정 후 학습 모드와 추론 모드 forward의 logits가 정확히 같은지 확인한다.

## 결과와 재개

각 output 폴더에 다음을 저장한다.

- `config.json`, `split.json`: 설정과 데이터 분할.
- `epochs.jsonl`: total/main/aux train loss, LR, optimizer step 수, validation loss/Top-1.
- `last.pt`, `best.pt`: 모델, quantizer, optimizer, epoch, best accuracy, RNG, 설정, split hash.
- `model_state.pt`: 선택된 모델의 state dict. QAT는 FP32 master weights와 quantizer 상태를 포함한다.
- `metrics.json`, `metrics.csv`: 최종 test와 모델 크기/속도 지표, 실행 환경.

중단된 실행은 **원래와 같은 설정**에 `--resume runs/1-2_w2a2/last.pt`를 추가한다.
동일한 output 폴더와 그 폴더의 best.pt가 필요하다. 정밀도, seed, 학습 길이 등 불일치는 오류로 처리한다.
일반 실행에서 비어 있지 않은 output을 덮어쓰지 않는다.
다시 평가하려면 원래 학습 옵션에 `--eval-checkpoint runs/1-2_w2a2/best.pt`와 새로운 `--output`을 지정한다.
`--epochs`, `--warmup-epochs` 등 checkpoint 설정도 원래 값과 맞춘다.

## 지표의 의미

| PDF 지표 | 결과 필드와 기준 |
|---|---|
| Top-1 accuracy | `top1_acc`: best validation checkpoint의 공식 test 정확도(%) |
| GFLOPs | `gflops`: batch 1, MAC=2 FLOPs, 추론에 실행된 Conv/Linear, ViT QK/AV 및 Cropr QK. bias/norm/activation/sorting/quantization 비용 제외 |
| Params | `params`: 보조 head를 포함한 전체 학습 파라미터. `inference_params`: 추론에서 사용하지 않는 보조 분기 제외. observer buffer 제외 |
| Storage cost | `storage_model_state_bytes`: 실제 state 파일 크기. `storage_estimated_packed_bytes`: packed weight와 FP32 파라미터, scale/zero point의 이론 payload 크기 |
| Token pruning ratio | `token_pruning_ratio`: LLF 복원 전 최대 patch token 제거 비율(CLS 제외). `final_token_pruning_ratio`: 마지막 block 입력 기준. Cropr off면 둘 다 0 |
| Latency | `latency_ms_mean/median/p95`: batch 1, 장치에 올린 입력, forward만, warmup 10회 후 100회 측정. `--device cuda` 평가에서는 TensorRT 엔진 시간도 잰다: QAT 실험은 `integer_latency_ms*`(INT8), A1은 `tensorrt_fp32_latency_ms*`(FP32) |
| Throughput | `integer_throughput_ips`(QAT·B3 PTQ), `tensorrt_fp32_throughput_ips`(A1·B3 FP32): batch별 TensorRT 엔진 images/s의 최대값. batch별 값은 `*_by_batch`. 기본 batch 32이고 `--throughput-batch-sizes`로 바꾸거나 끈다([아래](#throughput-측정)) |

GFLOPs와 Params는 양자화 bit 수만 줄여도 감소하지 않는다. Storage 추정에는 파일 형식/정렬/런타임 overhead가
포함되지 않으며 실제 저장 크기로 보고하지 않는다. QAT latency의 `latency_backend=fake_quant_fp32`는
fake quantization 비용까지 포함한 FP32 연산 시간이라 정수 실행 속도가 아니다.
그래서 모든 실험의 평가는 `utils/tensorrt.py`의 `deployment_latency`로 TensorRT 엔진 시간을 따로 잰다(CUDA와 TensorRT가 있을 때).
- QAT 실험(A2/A3/A4/B1/B2): `utils/int8.py`가 학습한 grid를 유지한 INT8 Q/DQ 복사본을 만든다. 8bit 코드는 128만큼 옮겨 signed INT8에 담고,
  zero point·offset은 bias나 행/열 합 보정으로 FP32에 남긴다. 결과는 `integer_latency_ms*`다. A3는 dense·pruned 각각을 잰다.
- A1: 같은 백엔드의 FP32 엔진 시간을 `tensorrt_fp32_latency_ms*`에 기록한다.
- B3: PTQ 모드는 보정한 grid의 INT8 엔진(`integer_latency_ms*`), FP32 모드는 FP32 엔진(`tensorrt_fp32_latency_ms*`)을 잰다. 변환은 [B3/int8.py](../B3/int8.py)다.
- 측정할 수 없으면(CPU 평가, TensorRT 미설치, 엔진 실패) 값은 `null`이고 `*_note`에 이유가 남는다. 엔진과 레이어 보고서는 `output/tensorrt/`에 저장된다.
- B1은 CPU에서 oneDNN INT8 커널로 `integer_latency_ms`를 잴 수도 있다(`--device cpu`).

이 값들은 INT8 커널 시간이며 2/4bit 저장·연산의 이점은 포함하지 않는다. TensorRT가 실제로 INT8 커널을 골랐는지는 `*_layers_file`로 확인한다.
실제 저비트 추론 속도/저장 비용 연구에는 별도 packed export와 지원 kernel이 필요하다.
CUDA 측정은 전후 synchronize를 수행한다. 장치명, 라이브러리 버전, CPU thread 수도 결과에 저장한다.
`tokens_per_block`, `tokens_after_pruning`에 실제 관측한 token 수를 저장한다.
현재 저장 파일과 packed storage 추정에는 학습용 보조 head/aggregation 분기도 포함된다.

## Throughput 측정

평가(학습 마지막의 최종 평가와 `--eval-checkpoint` 평가)는 latency 뒤에 batch별 throughput을 잰다. 구현은 [utils/throughput.py](../utils/throughput.py)다.

```powershell
python -m A2.inference --eval-checkpoint A2/runs/seed42/best.pt --data-root data --output A2/runs/eval                                   # batch 32 (기본)
python -m A2.inference --eval-checkpoint A2/runs/seed42/best.pt --data-root data --output A2/runs/eval --throughput-batch-sizes 8 32 128   # 여러 batch
python -m A2.inference --eval-checkpoint A2/runs/seed42/best.pt --data-root data --output A2/runs/eval --throughput-batch-sizes           # 건너뜀
```

- `images/s = batch size / 중앙값 GPU forward 시간`. 조건은 latency와 같다(장치에 올린 입력, forward만, AMP/TF32 off, warmup·반복은 `--latency-*`). 영상 한 장을 batch만큼 복제하며, pruning 후 token 수가 고정이라 계산량은 입력 내용과 무관하다.
- ONNX shape가 고정이라 **batch 크기마다 TensorRT 엔진을 따로 빌드한다.** 엔진 빌드는 실험과 GPU에 따라 수 분~1시간 이상 걸리므로, 기존 batch 1 엔진에 batch 크기마다 시간이 더해진다.
- 결과: QAT 실험(A2/A4/B1/B2)과 B3 PTQ는 `integer_throughput_{ips,best_batch,by_batch,note}`, A1과 B3 FP32는 `tensorrt_fp32_throughput_*`. `*_ips`는 batch별 값의 최대, `*_best_batch`는 그 batch 크기, `*_by_batch`는 `{"batch": images/s}`이고 실패한 batch만 `null`이다. 측정하지 못하면(끔, CPU 평가, TensorRT 없음) 값은 `null`이고 `*_note`에 이유가 남는다.
- 매 forward마다 GPU를 동기화하는 직렬 실행의 시간이라, 요청이 겹치는 서비스 환경의 처리량보다 낮을 수 있다. `*_ips`는 batch 크기가 다른 실행끼리 비교하지 말고 `*_best_batch`가 같은지 확인한다.
- 측정이 길어질 수 있어 test 평가 직후 `test_metrics.json`에 test 결과를 먼저 저장한다. 측정이 끝나면 `metrics.json`이 만들어진다.
- `--throughput-batch-sizes`에 1 미만 값은 시작할 때 거부한다.
- batch별 `.engine`/`.onnx`는 측정 후 지우고, `output/tensorrt/*_throughput_b<N>.layers.json`은 남긴다.
- A3 `eval_pruning`은 dense와 pruned를 각각 재고 `comparison.json`에 batch별 `integer_throughput_speedup_by_batch`(pruned/dense)를 쓴다. 옵션은 `A3.eval_pruning`의 `--throughput-batch-sizes`다.
- 논문(Cropr, A100, AMP) 수치와 직접 비교하지 않는다.

## 검증

```powershell
python -m pytest tests A3/tests A4/tests B1/tests B2/tests -q
```

양자화 level/gradient, observer 고정, 학습/추론 양자화 일치, 초기값 및 fake quant off 출력 일치,
W2A2/W2A8/W4A4/W4A8 backward, split disjointness, 마지막 accumulation 처리,
FP32/QAT checkpoint 재개 재현, GFLOPs 공식, 실제 Food101 loader를 통과하는 생성 이미지 fixture의
학습→검증→저장→최종 평가→재개→재평가 경로를 검증한다.
fixture의 결과는 Food-101 실제 정확도나 수렴 검증 결과가 아니다.

2026-10-14 초기 구현 검증 결과: CPU 환경(Python 3.11, PyTorch 2.14.1+cpu,
torchvision 0.16.2+cu121)에서 timm 0.9.16 및 별도 임시 설치한 timm 1.0.3 각각
**23개 테스트가 통과**했다. CLI 도움말, Python 컴파일 검사도 통과했다.
당시 시스템 Python에서는 torchvision native image extension 로딩 경고가 있었고,
PIL 이미지 경로로 CPU 테스트를 수행했다.

옵션 기반 구조로 정리한 뒤 timm 0.9.16 환경에서 **30개 테스트가 통과**했다.
기존 23개 회귀 검증에 더해 옵션으로 ViT-Small 선택, 정밀도 옵션,
잘못된 observer 설정 거부, 공통 runner에 다른 모델/학습/평가/지표 함수를 연결하는 경로를 검증했다.

Conda `vitqat` 환경(Python 3.10.22, PyTorch 2.3.0+cu121, torchvision 0.18.0+cu121,
timm 1.0.3)을 새로 생성한 뒤 **34개 테스트가 모두 통과**했다.
`pip check`는 의존성 충돌이 없었고, torchvision native 연산 및 CUDA 12.1 사용을 확인했다.
RTX 3060 Laptop GPU에서 224×224 입력의 FP32/W2A2/W4A4/W4A8 forward,
backward, optimizer step, latency 측정을 검증했다. GPU가 없는 환경에서는 이 4개 테스트를 건너뛴다.
실제 Food-101 전체 학습, RTX 4090 latency, 저비트 native kernel 성능은 아직 검증하지 않았다.

2026-10-15 Cropr 원본 보존 adapter 적용 후 Conda `vitqat` 환경에서 전체 **48개 테스트가 통과**했다
(`219.01s`, 경고 1개). Cropr on/off, LLF, QAT 적용 범위(all/backbone), 원본 생성자와의 동등성,
auxiliary loss의 query gradient, checkpoint 재개, 공통 학습 파이프라인 및 CUDA 실행을 포함한다.
`git status --short -- cropr`와 `git diff -- cropr`에서 원본 소스 변경이 없음을 확인했다.

구현 참고: [PyTorch FakeQuantize](https://docs.pytorch.org/docs/stable/generated/torch.ao.quantization.fake_quantize.FakeQuantize.html),
[torchvision Food101](https://docs.pytorch.org/vision/main/_modules/torchvision/datasets/food101.html).
