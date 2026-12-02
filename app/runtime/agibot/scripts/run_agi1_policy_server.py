#!/usr/bin/env python3
"""Run the official GR00T policy with a verifiable AGI1 checkpoint identity."""

import argparse
from pathlib import Path
import sys

RUNTIME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RUNTIME))

from agibot.tools.g2_xichong_policy_identity import checkpoint_identity
from agibot.tools.g2_xichong_checkpoint_runtime import prepare_runtime_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--embodiment-tag", default="NEW_EMBODIMENT")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5567)
    args = parser.parse_args()

    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.server_client import PolicyServer

    from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract

    XichongPolicyContract().validate_checkpoint(Path(args.model_path))
    identity = checkpoint_identity(args.model_path)
    print(f"AGI1 checkpoint identity: {identity}", flush=True)
    runtime_checkpoint = prepare_runtime_checkpoint(
        identity["model_path"], RUNTIME.parent / ".checkpoint_runtime",
        backbone_path=RUNTIME.parent.parent / "models/Cosmos-Reason2-2B",
        # The installed FlashAttention varlen kernel failed on model 1030
        # three-view/480px inputs on this RTX 4090. Use PyTorch SDPA instead.
        use_flash_attention=False,
    )
    print(f"AGI1 local-backbone runtime checkpoint: {runtime_checkpoint}", flush=True)
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
        model_path=str(runtime_checkpoint),
        device=args.device,
        strict=True,
    )
    if checkpoint_identity(args.model_path) != identity:
        raise RuntimeError("checkpoint changed while the policy was loading; restart worker")
    with PolicyServer(policy=policy, host=args.host, port=args.port) as server:
        server.register_endpoint("get_checkpoint_identity", lambda: identity, requires_input=False)
        try:
            server.run()
        except KeyboardInterrupt:
            print("AGI1 policy server stopping.", flush=True)


if __name__ == "__main__":
    main()
