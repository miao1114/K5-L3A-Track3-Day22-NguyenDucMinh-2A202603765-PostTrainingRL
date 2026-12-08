"""Tests for R6.2 verifier patch, Bonus S3 JSON verifier, and Bonus S4 Dr. GRPO/GSPO."""

import math
import pytest

from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.dr_grpo import (
    clipped_sequence_loss,
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_importance_ratio,
)
from submission.stretch.json_verifier import verify_json_net_quantity
from submission.stretch.patch_verifier import patched_verify_final_line


def test_r62_patch_blocks_new_exploit_and_preserves_valid():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert patched_verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    assert patched_verify_final_line("Tồn đầu 50, xuất 50.\nĐáp số: 0", "0", False) == 1.0
    assert patched_verify_final_line("48 - 72 = -24\nĐáp số: -24", "-24", False) == 1.0


def test_s3_json_verifier():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('{"net_quantity": -24}', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0
    # Duplicate keys rejected
    assert verify_json_net_quantity('{"net_quantity": 999, "net_quantity": 135}', "135") == 0.0
    # Booleans rejected (even though isinstance(True, int) in Python)
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0
    # Wrong value, float, string, extra keys, truncated
    assert verify_json_net_quantity('{"net_quantity": 136}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135, "extra": 1}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0


def test_s4_dr_grpo_and_gspo_hand_calculations():
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], 4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert dr_grpo_aggregate_loss([[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]], 4) == pytest.approx(0.25)
    ratio = sequence_importance_ratio([0.1, 0.3])
    assert ratio == pytest.approx(math.exp(0.2))
    assert clipped_sequence_loss([0.1, 0.3], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-math.exp(0.2))
    assert clipped_sequence_loss([0.4, 0.4], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.28)
