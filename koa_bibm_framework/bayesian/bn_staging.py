# -*- coding: utf-8 -*-
"""
Bayesian Network Conditional Dependency Modeling and MAP Inference (Section III.D.3).

Implements:
  1. Training-fold quantile/uniform feature discretization into categorical bins
  2. Peter-Clark (PC) constraint-based structure learning at significance level alpha = 0.01
  3. Maximum Likelihood Estimation (MLE) of Conditional Probability Tables (CPTs):
         P(X_i = x | Pa(X_i) = pa) = N(X_i = x, Pa(X_i) = pa) / N(Pa(X_i) = pa)
  4. Maximum A Posteriori (MAP) staging inference:
         Y_hat = argmax_{y in Y} P(Y = y | X_obs)
  5. Exact Information Gain IG(X_i; Y) estimation for Stage 3 CDSA feedback attention.

Compatible with both pgmpy 0.1.x (`BayesianNetwork`) and pgmpy 1.x (`DiscreteBayesianNetwork`).
"""
import inspect
from typing import Dict, List, Optional, Sequence, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

try:
    from pgmpy.models import DiscreteBayesianNetwork as _PgmpyBN
except ImportError:
    from pgmpy.models import BayesianNetwork as _PgmpyBN

from pgmpy.estimators import MaximumLikelihoodEstimator, PC
from pgmpy.inference import VariableElimination


TARGET_NODE = "KOA_stage"


def _compute_discrete_ig(x_col: np.ndarray, y_col: np.ndarray, n_x: int, n_y: int = 3) -> float:
    """Exact empirical mutual information (information gain) IG(X_i; Y) in nats."""
    n = float(len(y_col))
    if n <= 0:
        return 0.0
    joint = np.bincount(x_col * n_y + y_col, minlength=n_x * n_y).reshape(n_x, n_y).astype(np.float64)
    pxy = joint / n
    px = np.sum(pxy, axis=1, keepdims=True)
    py = np.sum(pxy, axis=0, keepdims=True)
    denom = px @ py
    nz = (pxy > 0) & (denom > 0)
    return max(0.0, float(np.sum(pxy[nz] * np.log(pxy[nz] / denom[nz]))))


class BayesianDependencyStagingModel:
    """
    Leakage-free Bayesian Network for KOA staging (early-to-mild=0, moderate=1, severe=2)
    and structure-level feature relevance quantification.
    """
    def __init__(
        self,
        n_bins: int = 3,
        discretize_strategy: str = "quantile",
        pc_significance_level: float = 0.01,
        pc_ci_test: str = "chi_square",
        pc_max_cond_vars: int = 3,
        max_parents_per_node: int = 3,
        mle_laplace_eps: float = 1e-3,
        num_classes: int = 3,
    ):
        self.n_bins = int(n_bins)
        self.discretize_strategy = discretize_strategy
        self.alpha = float(pc_significance_level)
        self.ci_test = pc_ci_test
        self.max_cond_vars = int(pc_max_cond_vars)
        self.max_parents = int(max_parents_per_node)
        self.mle_eps = float(mle_laplace_eps)
        self.num_classes = int(num_classes)

        self.feature_names_: List[str] = []
        self.discretizer_: Optional[KBinsDiscretizer] = None
        self.bn_model_: Optional[_PgmpyBN] = None
        self.inference_: Optional[VariableElimination] = None
        self.ig_scores_: Dict[str, float] = {}
        self.learned_edges_: List[Tuple[str, str]] = []

    def _discretize_fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        disc_kwargs = dict(n_bins=self.n_bins, encode="ordinal", strategy=self.discretize_strategy)
        sig = inspect.signature(KBinsDiscretizer.__init__)
        if "subsample" in sig.parameters:
            disc_kwargs["subsample"] = None
        self.discretizer_ = KBinsDiscretizer(**disc_kwargs)
        X_disc = self.discretizer_.fit_transform(X_train)
        return np.clip(np.rint(X_disc).astype(np.int32), 0, self.n_bins - 1)

    def _discretize_transform(self, X: np.ndarray) -> np.ndarray:
        if self.discretizer_ is None:
            raise RuntimeError("Discretizer has not been fitted.")
        X_disc = self.discretizer_.transform(X)
        return np.clip(np.rint(X_disc).astype(np.int32), 0, self.n_bins - 1)

    def _sanitize_pdag_to_valid_dag(
        self,
        raw_edges: Sequence[Tuple[str, str]],
        all_nodes: Sequence[str],
        node_priority: Dict[str, float],
    ) -> List[Tuple[str, str]]:
        """
        Convert raw PC edges (which may contain bidirectional undirected PDAG pairs)
        into a guaranteed acyclic DAG with bounded parent cardinality for reliable MLE CPT estimation.
        """
        dag = nx.DiGraph()
        dag.add_nodes_from(all_nodes)

        edge_set = set((str(u), str(v)) for u, v in raw_edges if u != v)
        candidate_directed: List[Tuple[float, str, str]] = []
        visited_pairs = set()

        for u, v in edge_set:
            pair_key = tuple(sorted((u, v)))
            if pair_key in visited_pairs:
                continue
            visited_pairs.add(pair_key)

            if (v, u) in edge_set:
                # Undirected PDAG edge: orient top features INTO TARGET_NODE (X_i -> Y) up to
                # max_parents so P(Y | Pa(Y)) directly mirrors Eq. in Section III.D.3 & Fig. 2,
                # while keeping DAG acyclicity and compact CPTs.
                if u == TARGET_NODE:
                    src, dst = v, u
                elif v == TARGET_NODE:
                    src, dst = u, v
                elif node_priority.get(u, 0.0) >= node_priority.get(v, 0.0):
                    src, dst = u, v
                else:
                    src, dst = v, u
            else:
                src, dst = u, v

            score = node_priority.get(src, 0.0) + node_priority.get(dst, 0.0)
            if src == TARGET_NODE or dst == TARGET_NODE:
                score += 10.0  # prioritize direct stage dependency edges
            candidate_directed.append((score, src, dst))

        # Insert edges greedily in priority order while guaranteeing acyclicity & parent bound
        candidate_directed.sort(key=lambda item: -item[0])
        for _, src, dst in candidate_directed:
            if dag.in_degree(dst) >= self.max_parents:
                # If KOA_stage already reached max_parents, allow reverse diagnostic edge Y -> X_i
                # so additional stage-dependent features remain in KOA_stage's Markov blanket!
                if dst == TARGET_NODE and dag.in_degree(src) < self.max_parents:
                    dag.add_edge(TARGET_NODE, src)
                    if not nx.is_directed_acyclic_graph(dag):
                        dag.remove_edge(TARGET_NODE, src)
                continue
            dag.add_edge(src, dst)
            if not nx.is_directed_acyclic_graph(dag):
                dag.remove_edge(src, dst)

        # Ensure KOA_stage is connected to top dependency features if strict alpha=0.01 left it isolated
        stage_neighbors = list(dag.predecessors(TARGET_NODE)) + list(dag.successors(TARGET_NODE))
        if len(stage_neighbors) == 0:
            ranked_feats = sorted(
                [n for n in all_nodes if n != TARGET_NODE],
                key=lambda n: -node_priority.get(n, 0.0),
            )
            for idx_f, feat in enumerate(ranked_feats[:min(len(ranked_feats), 10)]):
                if idx_f < self.max_parents and dag.in_degree(TARGET_NODE) < self.max_parents:
                    dag.add_edge(feat, TARGET_NODE)
                    if not nx.is_directed_acyclic_graph(dag):
                        dag.remove_edge(feat, TARGET_NODE)
                elif dag.in_degree(feat) < self.max_parents:
                    dag.add_edge(TARGET_NODE, feat)
                    if not nx.is_directed_acyclic_graph(dag):
                        dag.remove_edge(TARGET_NODE, feat)

        return list(dag.edges())

    def _run_pc_structure_learning(
        self,
        train_df: pd.DataFrame,
        node_priority: Dict[str, float],
    ) -> List[Tuple[str, str]]:
        """Learn BN dependency graph using the Peter-Clark (PC) algorithm at alpha = 0.01."""
        pc = PC(data=train_df)
        est_sig = inspect.signature(pc.estimate)
        kwargs = {"significance_level": self.alpha}
        if "ci_test" in est_sig.parameters:
            kwargs["ci_test"] = self.ci_test
        if "max_cond_vars" in est_sig.parameters:
            kwargs["max_cond_vars"] = self.max_cond_vars
        if "show_progress" in est_sig.parameters:
            kwargs["show_progress"] = False
        if "return_type" in est_sig.parameters:
            kwargs["return_type"] = "pdag"

        try:
            learned_graph = pc.estimate(**kwargs)
            raw_edges = list(learned_graph.edges())
        except Exception:
            # Fallback minimal call if pgmpy version differs in optional kwargs
            learned_graph = pc.estimate(significance_level=self.alpha)
            raw_edges = list(learned_graph.edges())

        return self._sanitize_pdag_to_valid_dag(
            raw_edges=raw_edges,
            all_nodes=list(train_df.columns),
            node_priority=node_priority,
        )

    def _smooth_mle_cpds_against_zero_counts(self, model: _PgmpyBN) -> None:
        """
        Preserve exact Maximum Likelihood frequencies N(X_i=x, Pa=pa)/N(Pa=pa) while adding a
        tiny epsilon floor (`self.mle_eps`) so unseen test parent configurations never cause
        zero-division / NaN during VariableElimination MAP inference.
        """
        if self.mle_eps <= 0.0:
            return
        for cpd in model.get_cpds():
            vals = np.asarray(cpd.values, dtype=np.float64)
            vals = np.nan_to_num(vals, nan=1.0 / float(vals.shape[0]))
            vals = vals + self.mle_eps
            sums = np.sum(vals, axis=0, keepdims=True)
            cpd.values = vals / np.maximum(sums, 1e-12)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Sequence[str],
    ) -> "BayesianDependencyStagingModel":
        """
        Fit discretization, PC structure learning (alpha=0.01), MLE CPT estimation,
        and feature Information Gain IG(X_i; Y) strictly on the training fold.
        """
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.int32)
        self.feature_names_ = [str(n) for n in feature_names]

        X_disc = self._discretize_fit_transform(X_arr)

        # Compute exact IG(X_i; Y) on the training fold
        self.ig_scores_ = {}
        for j, fname in enumerate(self.feature_names_):
            self.ig_scores_[fname] = _compute_discrete_ig(
                X_disc[:, j], y_arr, n_x=self.n_bins, n_y=self.num_classes
            )

        train_df = pd.DataFrame(X_disc, columns=self.feature_names_)
        train_df[TARGET_NODE] = y_arr

        # Structure learning via PC algorithm (alpha = 0.01)
        dag_edges = self._run_pc_structure_learning(train_df, node_priority=self.ig_scores_)
        self.learned_edges_ = dag_edges

        model = _PgmpyBN(dag_edges)
        model.add_nodes_from(train_df.columns)

        state_names = {fname: list(range(self.n_bins)) for fname in self.feature_names_}
        state_names[TARGET_NODE] = list(range(self.num_classes))

        # Parameter estimation via Maximum Likelihood Estimation (Section III.D.3)
        mle = MaximumLikelihoodEstimator(model=model, data=train_df, state_names=state_names)
        cpds = mle.get_parameters()
        model.add_cpds(*cpds)
        self._smooth_mle_cpds_against_zero_counts(model)
        model.check_model()

        self.bn_model_ = model
        self.inference_ = VariableElimination(model)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Compute exact posterior probabilities P(Y = y | X_obs) for y in {0, 1, 2}
        via Variable Elimination over the learned Bayesian Network.
        """
        if self.bn_model_ is None or self.inference_ is None:
            raise RuntimeError("BayesianDependencyStagingModel must be fitted before inference.")

        X_disc = self._discretize_transform(np.asarray(X, dtype=np.float64))
        active_nodes = set(self.bn_model_.nodes())
        probs = np.zeros((X_disc.shape[0], self.num_classes), dtype=np.float64)

        query_sig = inspect.signature(self.inference_.query)
        has_progress = "show_progress" in query_sig.parameters

        for i in range(X_disc.shape[0]):
            evidence = {
                fname: int(X_disc[i, j])
                for j, fname in enumerate(self.feature_names_)
                if fname in active_nodes
            }
            try:
                if has_progress:
                    q_res = self.inference_.query(variables=[TARGET_NODE], evidence=evidence, show_progress=False)
                else:
                    q_res = self.inference_.query(variables=[TARGET_NODE], evidence=evidence)
                p_vec = np.asarray(q_res.values, dtype=np.float64).ravel()
                p_sum = float(np.sum(p_vec))
                probs[i] = (p_vec / p_sum) if p_sum > 0 else (np.ones(self.num_classes) / self.num_classes)
            except Exception:
                probs[i] = np.ones(self.num_classes, dtype=np.float64) / float(self.num_classes)

        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Perform Maximum A Posteriori (MAP) inference (Section III.D.3):
            Y_hat = argmax_{y in Y} P(Y = y | X_obs)
        """
        posteriors = self.predict_proba(X)
        return np.argmax(posteriors, axis=1).astype(np.int32)

    def get_feature_ig_vector(self) -> np.ndarray:
        """Return IG(X_i; Y) vector aligned with `self.feature_names_` for CDSA Eq. (2)."""
        return np.array([self.ig_scores_.get(fn, 0.0) for fn in self.feature_names_], dtype=np.float64)

    def get_markov_blanket_of_stage(self) -> List[str]:
        """Return features belonging to the Markov blanket of `KOA_stage` in the learned DAG."""
        if self.bn_model_ is None:
            return []
        try:
            return list(self.bn_model_.get_markov_blanket(TARGET_NODE))
        except Exception:
            g = nx.DiGraph(self.learned_edges_)
            parents = set(g.predecessors(TARGET_NODE))
            children = set(g.successors(TARGET_NODE))
            spouses = set()
            for ch in children:
                spouses.update(g.predecessors(ch))
            spouses.discard(TARGET_NODE)
            return sorted(parents | children | spouses)
