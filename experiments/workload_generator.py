"""Deterministic synthetic transaction workload generator for Q-BlockOpt Phase 1.

All generated accounts, keys, and transactions are strictly SYNTHETIC and
TEST-ONLY. Generated datasets are hashed with SHA-256 and recorded in a
manifest so future experimental groups (G2-G9) can verify exact input parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from blockchain.account import KeyPair, derive_fee_collector_keypair, derive_test_keypair
from blockchain.state import AccountState
from blockchain.transaction import Transaction, create_signed_transaction

VALID_PROFILES = ("uniform", "hotspot", "high_conflict", "invalid")
VALID_ARRIVAL_PATTERNS = ("constant", "bursty")


@dataclass
class GeneratedWorkload:
    """Container holding a deterministic synthetic workload and its initial state."""

    workload_id: str
    profile: str
    num_transactions: int
    num_accounts: int
    seed: int
    arrival_pattern: str
    arrival_rate_tps: float
    initial_state: AccountState
    keypairs: list[KeyPair]
    transactions: list[Transaction]
    dataset_hash: str
    generation_time_ns: int
    metadata: dict[str, Any]
    is_synthetic: bool = True


def compute_dataset_hash(transactions: list[Transaction]) -> str:
    """Compute a deterministic SHA-256 hash over ordered transaction IDs and signatures."""
    hasher = hashlib.sha256()
    for tx in transactions:
        hasher.update(f"{tx.tx_id}:{tx.signature}\n".encode("utf-8"))
    return hasher.hexdigest()


def _generate_arrival_times(
    rng: np.random.Generator,
    n_tx: int,
    arrival_rate_tps: float,
    pattern: str,
) -> np.ndarray:
    """Generate monotonically non-decreasing simulated arrival timestamps (seconds)."""
    if n_tx <= 0:
        return np.array([], dtype=float)
    if arrival_rate_tps <= 0:
        raise ValueError(f"arrival_rate_tps must be positive, got {arrival_rate_tps}")
    mean_gap = 1.0 / float(arrival_rate_tps)
    if pattern == "constant":
        gaps = np.full(n_tx, mean_gap, dtype=float)
        gaps[0] = 0.0
    elif pattern == "bursty":
        # Alternating quiet and burst periods (5x burst intensity during 20% of slots)
        burst_mask = rng.random(n_tx) < 0.20
        gaps = np.where(burst_mask, mean_gap * 0.2, mean_gap * 1.2)
        gaps[0] = 0.0
    else:
        raise ValueError(f"Unsupported arrival pattern: {pattern!r}. Choose from {VALID_ARRIVAL_PATTERNS}.")
    return np.cumsum(gaps)


def generate_synthetic_workload(
    num_transactions: int,
    seed: int = 42,
    profile: str = "uniform",
    num_accounts: int = 1000,
    initial_balance: int = 1_000_000_000,
    min_amount: int = 1,
    max_amount: int = 1000,
    fee: int = 10,
    arrival_rate_tps: float = 2000.0,
    arrival_pattern: str = "constant",
    hotspot_fraction: float = 0.10,
    hotspot_tx_share: float = 0.80,
    high_conflict_accounts: int = 10,
    invalid_ratios: dict[str, float] | None = None,
    keypair_cache: list[KeyPair] | None = None,
) -> GeneratedWorkload:
    """Generate a reproducible synthetic workload with Ed25519-signed transactions.

    Parameters
    ----------
    num_transactions:
        Number of transactions to generate.
    seed:
        Random seed controlling accounts, selections, amounts, and arrivals.
    profile:
        One of ``"uniform"``, ``"hotspot"``, ``"high_conflict"``, ``"invalid"``.
    num_accounts:
        Number of synthetic user accounts (excludes designated fee collector).
    keypair_cache:
        Optional pre-derived keypairs matching ``(seed, num_accounts)`` to avoid
        redundant key generation across parameter sweeps.
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported profile: {profile!r}. Choose from {VALID_PROFILES}.")
    if num_transactions <= 0:
        raise ValueError("num_transactions must be positive.")
    if num_accounts < 2:
        raise ValueError("num_accounts must be at least 2.")
    if min_amount <= 0 or max_amount < min_amount:
        raise ValueError("min_amount must be > 0 and max_amount >= min_amount.")
    if fee < 0:
        raise ValueError("fee must be non-negative.")

    t_gen_start = time.perf_counter_ns()
    rng = np.random.default_rng(seed)

    # Derive deterministic test-only Ed25519 keypairs (NOT suitable for production).
    if keypair_cache is not None and len(keypair_cache) == num_accounts:
        keypairs = keypair_cache
    else:
        keypairs = [derive_test_keypair(seed=seed, index=i) for i in range(num_accounts)]

    collector_kp = derive_fee_collector_keypair(seed=0)
    state = AccountState(fee_collector_address=collector_kp.address)
    for kp in keypairs:
        state.create_account(
            address=kp.address,
            initial_balance=initial_balance,
            nonce=0,
            public_key_hex=kp.public_key_hex,
        )

    arrival_times = _generate_arrival_times(rng, num_transactions, arrival_rate_tps, arrival_pattern)
    running_nonces = [0] * num_accounts
    transactions: list[Transaction] = []

    hotspot_count = max(1, int(round(num_accounts * hotspot_fraction)))
    conflict_count = max(2, min(num_accounts, high_conflict_accounts))

    # Counts for invalid profile injection
    ratios = invalid_ratios or {
        "invalid_signature": 0.05,
        "insufficient_balance": 0.05,
        "invalid_nonce": 0.05,
        "duplicate_tx": 0.05,
    }
    n_bad_sig = int(round(num_transactions * ratios.get("invalid_signature", 0.0))) if profile == "invalid" else 0
    n_bad_bal = int(round(num_transactions * ratios.get("insufficient_balance", 0.0))) if profile == "invalid" else 0
    n_bad_nonce = int(round(num_transactions * ratios.get("invalid_nonce", 0.0))) if profile == "invalid" else 0
    n_dup = int(round(num_transactions * ratios.get("duplicate_tx", 0.0))) if profile == "invalid" else 0

    invalid_slots: dict[int, str] = {}
    if profile == "invalid":
        total_invalid = n_bad_sig + n_bad_bal + n_bad_nonce + n_dup
        # Ensure slot 0 is valid so duplicate_tx always has a valid source transaction.
        available_slots = np.arange(1, num_transactions)
        rng.shuffle(available_slots)
        chosen = available_slots[: min(total_invalid, len(available_slots))]
        cursor = 0
        for label, count in (
            ("invalid_signature", n_bad_sig),
            ("insufficient_balance", n_bad_bal),
            ("invalid_nonce", n_bad_nonce),
            ("duplicate_tx", n_dup),
        ):
            for _ in range(count):
                if cursor < len(chosen):
                    invalid_slots[int(chosen[cursor])] = label
                    cursor += 1

    injected_counts = {
        "invalid_signature": 0,
        "insufficient_balance": 0,
        "invalid_nonce": 0,
        "duplicate_tx": 0,
    }

    last_valid_tx: Transaction | None = None

    for idx in range(num_transactions):
        if profile == "uniform" or profile == "invalid":
            sender_idx = int(rng.integers(0, num_accounts))
            receiver_idx = int(rng.integers(0, num_accounts - 1))
            if receiver_idx >= sender_idx:
                receiver_idx += 1
        elif profile == "hotspot":
            if rng.random() < hotspot_tx_share:
                receiver_idx = int(rng.integers(0, hotspot_count))
            else:
                receiver_idx = int(rng.integers(0, num_accounts))
            sender_idx = int(rng.integers(0, num_accounts))
            if sender_idx == receiver_idx:
                sender_idx = (sender_idx + 1) % num_accounts
        elif profile == "high_conflict":
            sender_idx = int(rng.integers(0, conflict_count))
            receiver_idx = int(rng.integers(0, conflict_count - 1))
            if receiver_idx >= sender_idx:
                receiver_idx += 1
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unsupported profile: {profile}")

        amount = int(rng.integers(min_amount, max_amount + 1))
        arrival_t = float(round(float(arrival_times[idx]), 9))
        slot_fault = invalid_slots.get(idx)

        if slot_fault == "duplicate_tx" and last_valid_tx is not None:
            # Emit exact duplicate transaction (same tx_id, signature, nonce).
            dup_tx = Transaction.from_dict(last_valid_tx.to_dict(include_timings=False))
            transactions.append(dup_tx)
            injected_counts["duplicate_tx"] += 1
            continue

        if slot_fault == "invalid_nonce":
            # Deliberately skip ahead nonce without advancing valid sender nonce.
            bad_nonce = running_nonces[sender_idx] + 5
            tx = create_signed_transaction(
                sender_keypair=keypairs[sender_idx],
                receiver=keypairs[receiver_idx].address,
                amount=amount,
                fee=fee,
                nonce=bad_nonce,
                arrival_sim_time=arrival_t,
            )
            transactions.append(tx)
            injected_counts["invalid_nonce"] += 1
            continue

        if slot_fault == "insufficient_balance":
            # Deliberately request transfer exceeding account balance without advancing nonce.
            huge_amount = initial_balance + 1_000_000
            tx = create_signed_transaction(
                sender_keypair=keypairs[sender_idx],
                receiver=keypairs[receiver_idx].address,
                amount=huge_amount,
                fee=fee,
                nonce=running_nonces[sender_idx],
                arrival_sim_time=arrival_t,
            )
            transactions.append(tx)
            injected_counts["insufficient_balance"] += 1
            continue

        if slot_fault == "invalid_signature":
            # Sign with valid fields but flip the first byte of the signature without advancing nonce.
            tx = create_signed_transaction(
                sender_keypair=keypairs[sender_idx],
                receiver=keypairs[receiver_idx].address,
                amount=amount,
                fee=fee,
                nonce=running_nonces[sender_idx],
                arrival_sim_time=arrival_t,
            )
            sig_bytes = bytearray(bytes.fromhex(tx.signature))
            sig_bytes[0] ^= 0xFF
            tx.signature = bytes(sig_bytes).hex()
            transactions.append(tx)
            injected_counts["invalid_signature"] += 1
            continue

        # Standard valid transaction
        nonce = running_nonces[sender_idx]
        tx = create_signed_transaction(
            sender_keypair=keypairs[sender_idx],
            receiver=keypairs[receiver_idx].address,
            amount=amount,
            fee=fee,
            nonce=nonce,
            arrival_sim_time=arrival_t,
        )
        running_nonces[sender_idx] += 1
        transactions.append(tx)
        last_valid_tx = tx

    dataset_hash = compute_dataset_hash(transactions)
    gen_ns = time.perf_counter_ns() - t_gen_start
    workload_id = f"{profile}_n{num_transactions}_s{seed}_{arrival_pattern}"

    metadata: dict[str, Any] = {
        "workload_id": workload_id,
        "synthetic": True,
        "key_warning": "TEST-ONLY Ed25519 keys — NOT suitable for production.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "num_transactions": num_transactions,
        "num_accounts": num_accounts,
        "initial_balance": initial_balance,
        "min_amount": min_amount,
        "max_amount": max_amount,
        "fee": fee,
        "seed": seed,
        "arrival_pattern": arrival_pattern,
        "arrival_rate_tps": arrival_rate_tps,
        "hotspot_fraction": hotspot_fraction if profile == "hotspot" else None,
        "hotspot_tx_share": hotspot_tx_share if profile == "hotspot" else None,
        "high_conflict_accounts": high_conflict_accounts if profile == "high_conflict" else None,
        "injected_invalid_counts": injected_counts if profile == "invalid" else None,
        "dataset_hash": dataset_hash,
        "generation_time_ms": round(gen_ns / 1_000_000.0, 3),
    }

    return GeneratedWorkload(
        workload_id=workload_id,
        profile=profile,
        num_transactions=num_transactions,
        num_accounts=num_accounts,
        seed=seed,
        arrival_pattern=arrival_pattern,
        arrival_rate_tps=arrival_rate_tps,
        initial_state=state,
        keypairs=keypairs,
        transactions=transactions,
        dataset_hash=dataset_hash,
        generation_time_ns=gen_ns,
        metadata=metadata,
    )


def save_workload_jsonl(workload: GeneratedWorkload, directory: Path) -> Path:
    """Persist a generated workload to JSONL format for future experimental reuse."""
    directory.mkdir(parents=True, exist_ok=True)
    out_path = directory / f"{workload.workload_id}.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for tx in workload.transactions:
            fh.write(json.dumps(tx.to_dict(include_timings=False), separators=(",", ":")) + "\n")
    return out_path


def load_workload_jsonl(path: Path) -> list[Transaction]:
    """Load persisted transactions from a JSONL workload file."""
    transactions: list[Transaction] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                transactions.append(Transaction.from_dict(json.loads(line)))
    return transactions


def write_workload_manifest(entries: list[dict[str, Any]], directory: Path) -> Path:
    """Write ``workload_manifest.json`` recording metadata and hashes for all workloads."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "workload_manifest.json"
    manifest = {
        "schema_version": "1.0",
        "synthetic_dataset": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "workload_count": len(entries),
        "workloads": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
