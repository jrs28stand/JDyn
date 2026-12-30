# The covariance matrices of all posterior draws (`filter_covariance`, `smoothed_state_uncertainty`): one store, in memory or in a temporary file, read block by block; the bands are
# those of the draws kept as separate arrays, to the bit.
using Test, JDyn, Random
const DA = JDyn.JDynCore
@testset "bands of stored draws, on file: $file" for file in (false, true)
    g = MersenneTwister(2); draws = [randn(g, 7, 7, 120) for _ in 1:12]                    # 5,880 elements: two blocks
    limit = DA._DRAW_MEMORY[]; DA._DRAW_MEMORY[] = file ? 1000 : limit
    try
        D = DA._DrawArrays(14); at = [1:4; 6:13]                                             # draws 5 and 14 have failed
        for (k, X) in shuffle(g, collect(zip(at, draws))); DA.store!(D, k, X); end
        @test isempty(D.path) != file && (file ? filesize(D.path) == 8 * 5880 * 13 : size(D.data) == (5880, 14))
        path = D.path
        a, b = DA.covariance_bands(D, at, 0.9), DA.covariance_bands(draws, 0.9)
        @test all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(DA.CovarianceBands))
        @test size(a.deciles) == (7, 7, 120, 9) && isempty(D.data) && !isfile(path)
        @test_throws DimensionMismatch (E = DA._DrawArrays(2); DA.store!(E, 1, zeros(2, 2)); DA.store!(E, 2, zeros(3, 2)))
    finally
        DA._DRAW_MEMORY[] = limit
    end
end
