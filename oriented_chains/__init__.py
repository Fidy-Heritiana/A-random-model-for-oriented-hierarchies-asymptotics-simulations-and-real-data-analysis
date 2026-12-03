"""A random model for oriented hierarchies made of implicative chains.

The *chain model*: draw an Ewens partition of the n variables (parameter
theta), put a uniform oriented hierarchy on each block, and keep the result
only if every block is a chain a1 => a2 => ... => am.  The partition then has
probability proportional to theta^k prod_i (m_i - 1)! / C_{m_i - 1}, and the
generating function is exp(theta u S(z)), S(z) = sum_m z^m / binom(2m-2, m-1).

Modules
-------
model        exact laws (number of blocks, block sizes, largest block, likelihood)
asymptotics  the limit theorems (n^{3/5} blocks, CLT, Poisson, Gumbel)
sampling     exact sampler, rejection sampler, Ewens--Catalan comparison model
estimation   maximum likelihood for theta
trees        helpers for the trees carried by the blocks
data         real hierarchies shipped in data/
"""
from . import asymptotics
from .estimation import ThetaEstimate, estimate_theta, max_partition_loglik, mle_theta
from .model import (GibbsPartition, acceptance_probability, ewens_mean_blocks, mean_blocks,
                    size_profile, var_blocks)
from .sampling import (chain_block_sizes, chain_hierarchy, chain_hierarchy_by_rejection,
                       ewens_catalan_hierarchy, ewens_partition, uniform_tree)
from .trees import block_sizes, chain, height, is_chain, is_comb, leaves, size, to_string

__version__ = "2.0.0"
