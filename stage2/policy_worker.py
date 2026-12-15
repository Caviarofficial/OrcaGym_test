"""Run the frozen SmolVLA policy in a separate environment with no simulator."""

import argparse
from contextlib import redirect_stdout
import sys

import numpy as np


def policy_input(formatter, language, fields, images):
    import torch

    batch = {
        "task": language,
        "observation.robot_state": {
            "eef": {"pos": torch.tensor(fields[None, :3], dtype=torch.float32),
                    "quat": torch.tensor(fields[None, 3:7], dtype=torch.float32)},
            "gripper": {"qpos": torch.tensor(fields[None, 7:9], dtype=torch.float32)},
        },
    }
    for name, image in zip(("image", "image2"), images):
        batch[f"observation.images.{name}"] = (
            torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().div(255)
        )
    return formatter.observation(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--backbone", required=True)
    args = parser.parse_args()
    protocol = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.processor.env_processor import LiberoProcessorStep

        config = SmolVLAConfig.from_pretrained(args.checkpoint)
        config.vlm_model_name = args.backbone
        config.load_vlm_weights = False
        policy = SmolVLAPolicy.from_pretrained(
            args.checkpoint, config=config, strict=True
        ).to("cuda").eval()
        pre, post = make_pre_post_processors(
            policy_cfg=config, pretrained_path=args.checkpoint,
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": args.backbone}},
        )
        formatter = LiberoProcessorStep()
        protocol.write(b"ready\n")
        protocol.flush()
        stdin = sys.stdin.buffer
        while header := stdin.readline():
            if header.startswith(b"reset "):
                seed, language = header[6:].decode().rstrip("\n").split(" ", 1)
                torch.manual_seed(int(seed))
                policy.reset()
                continue
            if header != b"step\n":
                raise ValueError(f"Invalid command {header!r}")
            fields = np.frombuffer(stdin.read(9 * 8), dtype="<f8")
            rgb = np.frombuffer(stdin.read(2 * 256 * 256 * 3), dtype=np.uint8)
            images = rgb.reshape(2, 256, 256, 3).copy()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                batch = pre(policy_input(formatter, language, fields, images))
                action = post(policy.select_action(batch)).detach().float().cpu().numpy()
            protocol.write(np.asarray(action, dtype="<f4").reshape(7).tobytes())
            protocol.flush()


if __name__ == "__main__":
    main()
