"""Single-device LittleBit training and packed checkpoint inference."""
import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (AutoModelForCausalLM, AutoTokenizer, LlamaConfig,
                          LlamaForCausalLM, PreTrainedTokenizerFast)

from quantization.hub import LittleBitConfig, LittleBitModel
from quantization.modules import LittleBitLinear
from quantization.utils import apply_littlebit_patch


def tiny_llama():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|end|>")
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=512,
                         bos_token_id=None, eos_token_id=tokenizer.eos_token_id)
    return LlamaForCausalLM(config), tokenizer


def distillation_loss(model, teacher, batch):
    inputs = batch[:, :-1].contiguous()
    with torch.no_grad():
        target = teacher(inputs, output_hidden_states=True, use_cache=False)
    student = model(inputs, output_hidden_states=True, use_cache=False)
    log_probs = F.log_softmax(student.logits.float(), dim=-1)
    kl = F.kl_div(log_probs, F.softmax(target.logits.float(), dim=-1),
                  reduction="batchmean") / inputs.size(1)
    # Compare directions so large teacher activations cannot dominate the loss.
    hidden = torch.stack([
        1 - F.cosine_similarity(x.float(), y.float(), dim=-1).mean()
        for x, y in zip(student.hidden_states[1:], target.hidden_states[1:], strict=True)
    ]).mean()
    ce = F.nll_loss(log_probs.flatten(0, 1), batch[:, 1:].reshape(-1))
    return kl, hidden, ce


def settings(args):
    return {key: str(value) for key, value in vars(args).items()
            if key not in {"steps", "resume", "checkpoint_every", "prompt", "tokens"}}


def train(args, device):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose a new or empty --output directory.")
    if args.model:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                     use_safetensors=True)
        # Keep the large vocabulary matrices out of Adam's optimizer state.
        model.requires_grad_(False)
    else:
        model, tokenizer = tiny_llama()

    text = args.text.read_text(encoding="utf-8") if args.text else (
        "The sky is blue. The grass is green. The sun is bright.\n" * 40)
    # Tokenize the corpus once. Only individual windows enter the model.
    ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False, verbose=False))
    if len(ids) <= args.length or args.length > model.config.max_position_embeddings:
        raise ValueError("Use a --length shorter than the text and within the model context.")

    def evaluate(stage):
        if not getattr(args, "eval_text", None):
            return
        sample = args.eval_text.read_text(encoding="utf-8")
        tokens = tokenizer.encode(sample, add_special_tokens=False)
        if not 2 <= len(tokens) <= model.config.max_position_embeddings:
            raise ValueError("Evaluation text must fit one context and contain at least two tokens.")
        batch = torch.tensor([tokens], device=next(model.parameters()).device)
        model.eval()
        with torch.no_grad():
            value = model(input_ids=batch, labels=batch, use_cache=False).loss.item()
        print(f"{stage} evaluation loss ({len(tokens)-1} targets): {value:.4f}")
        model.train()

    evaluate("Dense")
    teacher = copy.deepcopy(model).requires_grad_(False).eval() if args.distill else None
    quant = LittleBitConfig(quant_func="SmoothSign", eff_bit=args.bits, use_itq=args.itq,
                            itq_n_iter=args.itq_iterations)
    print(f"{len(ids)} training tokens, {quant}, distillation={args.distill}")
    # SVD and optional ITQ run on CPU before moving the student to Metal.
    apply_littlebit_patch(model, quant, do_train=True)
    layers = [m for m in model.modules() if isinstance(m, LittleBitLinear)]
    if not layers:
        raise ValueError("Model has no compatible linear projections.")
    dtype = torch.bfloat16 if getattr(args, "bf16", False) else torch.float32
    if teacher is not None:
        teacher.to(dtype=dtype).to(device)
    model.to(dtype=dtype).to(device).train()
    if dtype == torch.bfloat16:
        # Keep small learned scales in FP32 so Adam updates survive rounding.
        for layer in layers:
            for name, param in layer.named_parameters():
                if name.startswith(("u", "v")):
                    param.data = param.data.float()
        print("BF16 teacher and student with FP32 scales and loss")
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(layers)} LittleBit layers, {sum(p.numel() for p in params):,} trainable parameters")
    evaluate("Quantized before training")
    optimizer = torch.optim.AdamW(params, lr=args.lr or (4e-5 if args.model else 0.002),
                                  foreach=False)
    windows = ids.unfold(0, args.length + 1, 1)
    checkpoint = args.output.with_name(args.output.name + ".resume.pt")
    start = 0
    if getattr(args, "resume", False):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if saved["settings"] != settings(args):
            raise ValueError("Resume with the same training settings and data.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        start = saved["step"]
        del saved
        print(f"Resuming after step {start}")
    started = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        batch = windows[torch.randint(len(windows), (args.batch,))].to(device)
        optimizer.zero_grad(set_to_none=True)
        if teacher is None:
            loss = model(input_ids=batch, labels=batch, use_cache=False).loss
        else:
            kl, hidden, ce = distillation_loss(model, teacher, batch)
            loss = 0.5 * (kl + ce) + hidden
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            details = "" if teacher is None else f" KL {kl.item():.4f} hidden {hidden.item():.4f} CE {ce.item():.4f}"
            print(f"step {step:4}  training loss {loss.item():.4f}{details}  {time.monotonic()-started:.1f}s")
        if teacher is not None and step % 100 == 0 and step < args.steps:
            evaluate(f"Step {step}")
        interval = getattr(args, "checkpoint_every", 0)
        if interval and step % interval == 0:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_suffix(".tmp")
            with LittleBitLinear.unpacked_state_dict():
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                rng=torch.get_rng_state(), step=step, settings=settings(args)), temporary)
            temporary.replace(checkpoint)
            print(f"Saved training state at step {step}")

    evaluate("Quantized after training")
    if device == "mps":
        print(f"MPS live tensors after training: {torch.mps.current_allocated_memory()/2**20:.0f} MiB")
    del optimizer, teacher
    model.zero_grad(set_to_none=True)
    # Pack signs on CPU, retaining the upstream checkpoint format.
    model.cpu().float().eval()
    LittleBitModel(model, quant, base_model_id=args.model).save_pretrained(str(args.output))
    tokenizer.save_pretrained(args.output)
    print(f"Saved packed model to {args.output}")


@torch.inference_mode()
def generate(path, prompt, count, device):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = LittleBitModel.from_pretrained(str(path), torch_dtype=torch.float32, device=device).eval()
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                       return_token_type_ids=False).to(device)
    output = model.generate(**inputs, max_new_tokens=count, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", help="Small dense Hugging Face model ID or directory")
    source.add_argument("--load", type=Path, help="Generate only from a packed directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/mac"))
    parser.add_argument("--text", type=Path, help="UTF-8 training file")
    parser.add_argument("--eval-text", type=Path, help="Short held-out UTF-8 sample for loss comparison")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save rolling optimizer state every N steps")
    parser.add_argument("--resume", action="store_true", help="Restore rolling state for this output path")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--length", type=int, default=64, help="Next-token targets per window")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--bits", type=float, default=0.8, help="Target effective bits per projection weight")
    parser.add_argument("--itq", action="store_true", help="Use LittleBit-2 initialization")
    parser.add_argument("--itq-iterations", type=int, default=50)
    parser.add_argument("--bf16", action="store_true", help="Use BF16 weights and activations, FP32 scales and loss")
    parser.add_argument("--distill", action="store_true", help="Match dense teacher logits and hidden states")
    parser.add_argument("--prompt", default="The sky is")
    parser.add_argument("--tokens", type=int, default=40)
    args = parser.parse_args()
    if args.distill and not args.model:
        parser.error("--distill requires --model")
    if args.itq_iterations < 1:
        parser.error("--itq-iterations must be positive")
    if args.lr is not None and args.lr <= 0:
        parser.error("--lr must be positive.")
    if min(args.steps, args.length, args.batch, args.tokens, args.bits) <= 0 or not args.prompt:
        parser.error("Use positive sizes and a nonempty prompt.")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("Metal is unavailable. Check PyTorch MPS access or pass --device cpu.")
    print(f"Device: {device}")
    if not args.load:
        train(args, device)
    print(generate(args.load or args.output, args.prompt, args.tokens, device))


if __name__ == "__main__":
    main()
