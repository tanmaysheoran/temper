"""Evolutionary outer-loop optimizers (Antithetic OpenAI-ES & CMA-ES) with CPU thread pinning."""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Callable

import numpy as np


def pin_cpu_threads() -> None:
    """Prevent BLAS / PyTorch thread over-subscription across worker processes."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


def centered_ranks(values: np.ndarray) -> np.ndarray:
    """Rank-normalize fitness values to [-0.5, +0.5] (Salimans et al. 2017)."""
    arr = np.asarray(values, dtype=np.float64)
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[np.argsort(arr)] = np.arange(arr.size, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr)
    return ranks / (arr.size - 1) - 0.5


class AntitheticOpenAIES:
    """Antithetic Evolution Strategy with rank shaping and Adam parameter updates."""

    def __init__(
        self,
        dim: int,
        population: int = 32,
        sigma: float = 0.12,
        lr: float = 0.04,
        seed: int = 0,
        init_mean: np.ndarray | None = None,
    ) -> None:
        if population < 4 or population % 2 != 0:
            raise ValueError("population must be an even integer >= 4")
        self.dim = int(dim)
        self.population = int(population)
        self.half_pop = self.population // 2
        self.sigma = float(sigma)
        self.lr = float(lr)
        self.rng = np.random.default_rng(seed)

        self.mean = np.zeros(self.dim, dtype=np.float64) if init_mean is None else np.asarray(init_mean, dtype=np.float64).copy()
        self.m = np.zeros(self.dim, dtype=np.float64)
        self.v = np.zeros(self.dim, dtype=np.float64)
        self.step_idx = 0
        self.best_theta = self.mean.copy()
        self.best_fitness = -np.inf

    def ask(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (candidates [pop, dim], noise [half_pop, dim])."""
        eps = self.rng.normal(0.0, 1.0, size=(self.half_pop, self.dim))
        pos = self.mean[None, :] + self.sigma * eps
        neg = self.mean[None, :] - self.sigma * eps
        candidates = np.concatenate([pos, neg], axis=0)
        return candidates, eps

    def tell(self, candidates: np.ndarray, eps: np.ndarray, fitnesses: np.ndarray) -> dict[str, float]:
        fit = np.asarray(fitnesses, dtype=np.float64)
        if fit.size != self.population:
            raise ValueError(f"Expected {self.population} fitnesses, got {fit.size}")

        best_idx = int(np.argmax(fit))
        if fit[best_idx] > self.best_fitness:
            self.best_fitness = float(fit[best_idx])
            self.best_theta = candidates[best_idx].copy()

        shaped = centered_ranks(fit)
        diff = shaped[: self.half_pop] - shaped[self.half_pop :]
        grad = (diff[:, None] * eps).mean(axis=0) / self.sigma

        # Adam ascent
        self.step_idx += 1
        b1, b2, eps_adam = 0.9, 0.999, 1e-8
        self.m = b1 * self.m + (1.0 - b1) * grad
        self.v = b2 * self.v + (1.0 - b2) * (grad * grad)
        m_hat = self.m / (1.0 - b1 ** self.step_idx)
        v_hat = self.v / (1.0 - b2 ** self.step_idx)
        self.mean += self.lr * m_hat / (np.sqrt(v_hat) + eps_adam)

        return {
            "mean_fitness": float(np.mean(fit)),
            "max_fitness": float(np.max(fit)),
            "best_fitness": float(self.best_fitness),
        }


class CMAES:
    """Clean NumPy implementation of (mu/mu_w, lambda)-CMA-ES for compact indirect genomes."""

    def __init__(
        self,
        dim: int,
        population: int | None = None,
        sigma: float = 0.15,
        seed: int = 0,
        init_mean: np.ndarray | None = None,
    ) -> None:
        self.dim = int(dim)
        self.lam = int(population) if population is not None else max(8, 4 + int(3 * np.log(max(self.dim, 2))))
        self.mu = self.lam // 2
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / np.sum(weights)
        self.mu_eff = 1.0 / np.sum(self.weights ** 2)

        n = self.dim
        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff))
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.mean = np.zeros(n, dtype=np.float64) if init_mean is None else np.asarray(init_mean, dtype=np.float64).copy()
        self.sigma = float(sigma)
        self.pc = np.zeros(n, dtype=np.float64)
        self.ps = np.zeros(n, dtype=np.float64)
        self.C = np.eye(n, dtype=np.float64)
        self.B = np.eye(n, dtype=np.float64)
        self.D = np.ones(n, dtype=np.float64)
        self.invsqrtC = np.eye(n, dtype=np.float64)
        self.eig_count = 0
        self.gen = 0
        self.rng = np.random.default_rng(seed)
        self.best_theta = self.mean.copy()
        self.best_fitness = -np.inf

    def ask(self) -> np.ndarray:
        z = self.rng.normal(0.0, 1.0, size=(self.lam, self.dim))
        y = (z * self.D[None, :]) @ self.B.T
        return self.mean[None, :] + self.sigma * y

    def tell(self, candidates: np.ndarray, fitnesses: np.ndarray) -> dict[str, float]:
        fit = np.asarray(fitnesses, dtype=np.float64)
        order = np.argsort(-fit)
        if fit[order[0]] > self.best_fitness:
            self.best_fitness = float(fit[order[0]])
            self.best_theta = candidates[order[0]].copy()

        selected = candidates[order[: self.mu]]
        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, None] * selected, axis=0)
        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)

        self.ps = (1.0 - self.cs) * self.ps + np.sqrt(self.cs * (2.0 - self.cs) * self.mu_eff) * (self.invsqrtC @ y_w)
        ps_norm = float(np.linalg.norm(self.ps))
        self.gen += 1
        hsig = float(ps_norm / np.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen)) / self.chi_n < (1.4 + 2.0 / (self.dim + 1.0)))
        self.pc = (1.0 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2.0 - self.cc) * self.mu_eff) * y_w

        artmp = (selected - old_mean[None, :]) / max(self.sigma, 1e-12)
        rank_mu = (artmp * self.weights[:, None]).T @ artmp
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * rank_mu
        )
        self.sigma *= float(np.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)))
        self.sigma = float(np.clip(self.sigma, 1e-4, 5.0))

        self.eig_count += 1
        if self.eig_count >= max(1, int(1.0 / (self.c1 + self.cmu) / max(self.dim, 1) / 10.0)):
            self.eig_count = 0
            self.C = np.triu(self.C) + np.triu(self.C, 1).T
            eigvals, B = np.linalg.eigh(self.C)
            eigvals = np.maximum(eigvals, 1e-12)
            self.D = np.sqrt(eigvals)
            self.B = B
            self.invsqrtC = B @ np.diag(1.0 / self.D) @ B.T

        return {
            "mean_fitness": float(np.mean(fit)),
            "max_fitness": float(np.max(fit)),
            "best_fitness": float(self.best_fitness),
            "sigma": float(self.sigma),
        }


class CPUPoolEvaluator:
    """Fork-based CPU worker pool with 1-thread BLAS/Torch pinning."""

    def __init__(self, workers: int = 4) -> None:
        self.workers = max(1, int(workers))
        self.pool = (
            mp.get_context("fork").Pool(self.workers, initializer=pin_cpu_threads)
            if self.workers > 1
            else None
        )

    def map(self, fn: Callable, items: list) -> list:
        if self.pool is None:
            pin_cpu_threads()
            return [fn(item) for item in items]
        return self.pool.map(fn, items)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None
