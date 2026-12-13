import pytest

from scripts.hosted import keys


def test_item_name_only_passes_no_vault_or_account():
    assert keys._op_cmd({"TTS_BENCH_OP_ITEM": "My Keys"}) == [
        "op", "item", "get", "My Keys", "--format", "json"]


def test_vault_and_account_are_passed_when_set():
    env = {"TTS_BENCH_OP_ITEM": "My Keys", "TTS_BENCH_OP_VAULT": "V", "TTS_BENCH_OP_ACCOUNT": "acct"}
    assert keys._op_cmd(env) == [
        "op", "item", "get", "My Keys", "--format", "json", "--vault", "V", "--account", "acct"]


def test_op_reference_sets_vault_and_item():
    assert keys._op_cmd({"TTS_BENCH_OP_ITEM": "op://V/My Keys"}) == [
        "op", "item", "get", "My Keys", "--format", "json", "--vault", "V"]


@pytest.mark.parametrize("env", [{}, {"TTS_BENCH_OP_ITEM": "  "}])
def test_missing_item_says_what_to_set(env):
    with pytest.raises(SystemExit, match="TTS_BENCH_OP_ITEM"):
        keys._op_cmd(env)


@pytest.mark.parametrize("ref", ["op://V", "op://V/", "op://V/item/field"])
def test_malformed_reference_is_rejected(ref):
    with pytest.raises(SystemExit, match="op://<vault>/<item>"):
        keys._op_cmd({"TTS_BENCH_OP_ITEM": ref})
