"""Offline checks for the single-device training path."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from mac import LittleBitModel, distillation_loss, generate, tiny_llama, train


class MacTrainingTest(unittest.TestCase):
    def check_run(self, device):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, tokenizer = tiny_llama()
            model.save_pretrained(root)
            tokenizer.save_pretrained(root)
            text = root / "data.txt"
            text.write_text("blue sky and green grass\n" * 10)
            args = SimpleNamespace(model=str(root), text=text, length=16, batch=1,
                                   output=root / "packed", bits=0.8, itq=True, itq_iterations=5,
                                   distill=device == "mps", bf16=device == "mps", lr=None, steps=2)
            train(args, device)
            state = load_file(args.output / "model.safetensors")
            prefix = "model.layers.0.self_attn.q_proj."
            self.assertEqual(state[prefix + "U_packed"].dtype, torch.int32)
            self.assertNotIn(prefix + "U", state)
            expected = model.lm_head.weight
            if args.bf16:
                expected = expected.bfloat16().float()
            torch.testing.assert_close(state["lm_head.weight"], expected)
            restored = LittleBitModel.from_pretrained(str(args.output), device=device,
                                                       torch_dtype=torch.float32)
            self.assertEqual(next(restored.parameters()).device.type, device)
            self.assertTrue(generate(args.output, "blue", 2, device).startswith("blue"))

    def test_teacher_receives_no_gradients(self):
        teacher, _ = tiny_llama()
        student, _ = tiny_llama()
        kl, hidden, ce = distillation_loss(student, teacher, torch.tensor([[1, 2, 3]]))
        self.assertGreater(kl.item(), 0)
        self.assertGreater(hidden.item(), 0)
        (0.5 * (kl + ce) + hidden).backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertGreater(student.lm_head.weight.grad.norm().item(), 0)

    def test_resume_matches_uninterrupted(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, tokenizer = tiny_llama()
            model.save_pretrained(root)
            tokenizer.save_pretrained(root)
            args = SimpleNamespace(model=str(root), text=None, length=16, batch=1,
                                   output=root / "split", bits=1.5, itq=True, itq_iterations=2,
                                   distill=True, lr=None, steps=1, checkpoint_every=1)
            torch.manual_seed(42)
            train(args, "cpu")
            args.output.rename(root / "first")
            args.resume = True
            args.steps = 2
            train(args, "cpu")
            args.output = root / "full"
            args.resume = False
            torch.manual_seed(42)
            train(args, "cpu")
            def latents(name):
                return torch.load(root / name, weights_only=True)["model"]
            torch.testing.assert_close(latents("split.resume.pt"), latents("full.resume.pt"))

    def test_cpu(self):
        self.check_run("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Metal required")
    def test_mps(self):
        self.check_run("mps")
