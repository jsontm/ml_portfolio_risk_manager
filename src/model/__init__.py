"""Online learning models, modern OPS strategies, and composable overlays."""

from src.model.epsilon_greedy import EpsilonGreedy, StockHistoryArm
from src.model.follow_the_regularized_leader import FollowTheRegularizedLeader
from src.model.hierarchical import (
    OnlineHRPPortfolio,
    OnlineMDPPortfolio,
    OnlineSchurPortfolio,
    solve_mdp,
    solve_schur_allocation,
    ward_seriation_order,
)
from src.model.learning_augmented import BlockRAMPortfolio
from src.model.modern_ops import (
    AdaHedgeMetaPortfolio,
    CompositeCostLBFTRLPortfolio,
    DampedOnlineNewtonPortfolio,
    LogBarrierFTRLPortfolio,
    LogBarrierONSPortfolio,
    MultiScaleDiscountedLBFTRLPortfolio,
    SoftBayesPortfolio,
    TsallisINFPortfolio,
    VolumetricBarrierFTRLPortfolio,
)
from src.model.overlays import (
    AdaptiveConformalRiskPortfolio,
    EDetectorRiskOverlay,
    TurnoverRegularizedPortfolio,
    project_l1_euclidean_no_trade,
    project_l1_kl_no_trade,
)
from src.model.portfolio_oco import (
    EpsilonGreedyPortfolio,
    EqualWeightPortfolio,
    ExponentiatedGradientPortfolio,
    FollowTheLeaderPortfolio,
    FTRLPredictorPortfolio,
    OnlineFeatureExtractor,
    PortfolioStrategy,
    RiskManagedPortfolio,
    SimplexFTRLPortfolio,
    project_capped_entropic_simplex,
    project_capped_simplex,
    project_simplex,
)
from src.model.regime_ml import (
    BOCPDAdaptiveSchurPortfolio,
    BOCPDDetector,
    BOCPDState,
    ContextualMetaPortfolio,
)
from src.model.risk_parity import (
    InverseVolatilityPortfolio,
    OnlineERCPortfolio,
    solve_spinu_erc,
)
from src.model.signals import LongShortTSMOMPortfolio, OnlineTSMOMPortfolio

__all__ = [
    "AdaHedgeMetaPortfolio",
    "AdaptiveConformalRiskPortfolio",
    "BOCPDAdaptiveSchurPortfolio",
    "BOCPDDetector",
    "BOCPDState",
    "BlockRAMPortfolio",
    "CompositeCostLBFTRLPortfolio",
    "ContextualMetaPortfolio",
    "DampedOnlineNewtonPortfolio",
    "EDetectorRiskOverlay",
    "EpsilonGreedy",
    "EpsilonGreedyPortfolio",
    "EqualWeightPortfolio",
    "ExponentiatedGradientPortfolio",
    "FTRLPredictorPortfolio",
    "FollowTheLeaderPortfolio",
    "FollowTheRegularizedLeader",
    "InverseVolatilityPortfolio",
    "LogBarrierFTRLPortfolio",
    "LogBarrierONSPortfolio",
    "LongShortTSMOMPortfolio",
    "MultiScaleDiscountedLBFTRLPortfolio",
    "OnlineERCPortfolio",
    "OnlineFeatureExtractor",
    "OnlineHRPPortfolio",
    "OnlineMDPPortfolio",
    "OnlineSchurPortfolio",
    "OnlineTSMOMPortfolio",
    "PortfolioStrategy",
    "RiskManagedPortfolio",
    "SimplexFTRLPortfolio",
    "SoftBayesPortfolio",
    "StockHistoryArm",
    "TsallisINFPortfolio",
    "TurnoverRegularizedPortfolio",
    "VolumetricBarrierFTRLPortfolio",
    "project_capped_entropic_simplex",
    "project_capped_simplex",
    "project_l1_euclidean_no_trade",
    "project_l1_kl_no_trade",
    "project_simplex",
    "solve_mdp",
    "solve_schur_allocation",
    "solve_spinu_erc",
    "ward_seriation_order",
]
