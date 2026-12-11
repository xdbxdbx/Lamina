// tests/ngram/ngram_rows_test.cpp - ngram_rows' rules (kernels/ngram.hpp, llama.cpp's qwen4exp.cpp), each on inputs
// where its rival reading, which gives row indices in range as well, gives other rows: the bigram heads (0-7) read the
// token and its newest predecessor, the trigram heads (8-15) both, `prev` oldest first; the products XORed, not
// summed, and wrapping modulo 2^64; each head's row the remainder of its vocabulary, not a mask, past its offset; an
// EOS among the predecessors cuts it and every older one to EOS, a missing one (-1) cuts as EOS does, token 0 is a
// token; the token's own EOS cuts nothing; each token of a batch its own predecessors.  The artifact's constants: the
// offsets the running sum of the vocabularies.  CPU only.
#include "lamina/kernels/ngram.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace k = lamina::kernels;

namespace {

int g_fail = 0;

void check(bool ok, const char* rule) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", rule);
    if (!ok) ++g_fail;
}

using Rows = std::vector<uint32_t>;

/// The rows of a token whose context is c0 (the token), c1 (its newest predecessor), c2 (the one before), the rule
/// written out: the bigram heads hash c0 and c1, the trigram heads all three
Rows rows_of(const k::PleConsts& c, int64_t c0, int64_t c1, int64_t c2) {
    const uint64_t bigram = ((uint64_t) c0 * c.mult[0]) ^ ((uint64_t) c1 * c.mult[1]);
    const uint64_t trigram = bigram ^ ((uint64_t) c2 * c.mult[2]);
    Rows r(k::PLE_N_HEADS);
    for (int h = 0; h < k::PLE_N_HEADS; ++h)
        r[(size_t) h] = (uint32_t) ((h < k::HEADS_PER_NGRAM ? bigram : trigram) % c.vocab[h] + c.offset[h]);
    return r;
}

/// ngram_rows of one token and its predecessors, oldest first
Rows rows(const k::PleConsts& c, int32_t token, int32_t older, int32_t newer) {
    const int32_t prev[k::NGRAM_SIZE - 1] = {older, newer};
    Rows r(k::PLE_N_HEADS);
    k::ngram_rows(&token, prev, 1, c, r.data());
    return r;
}

bool heads_equal(const Rows& a, const Rows& b, int from, int to) {
    for (int h = from; h < to; ++h)
        if (a[(size_t) h] != b[(size_t) h]) return false;
    return true;
}

}   // namespace

int main() {
    std::printf("ngram_rows_test\n");
    const k::PleConsts c = k::ple_artifact_consts();
    const int32_t eos = (int32_t) c.eos, tok = 151644, newer = 872, older = 198;

    const Rows r = rows(c, tok, older, newer);
    check(r == rows_of(c, tok, newer, older) && r != rows_of(c, tok, older, newer),
          "prev oldest first: the bigram heads read the newest predecessor");
    const Rows r_older = rows(c, tok, older + 1, newer);
    check(heads_equal(r, r_older, 0, k::HEADS_PER_NGRAM) &&
              !heads_equal(r, r_older, k::HEADS_PER_NGRAM, k::PLE_N_HEADS),
          "the older predecessor reaches the trigram heads alone");
    {
        k::PleConsts same = c;   // a predecessor equal to the token, under the token's multiplier: XOR cancels them
        same.mult[1] = same.mult[0];
        const Rows s = rows(same, tok, older, tok);
        bool first = true;
        for (int h = 0; h < k::HEADS_PER_NGRAM; ++h) first = first && s[(size_t) h] == same.offset[h];
        check(first, "XOR, not a sum: equal terms cancel, the bigram heads at their first rows");
    }
    {
        k::PleConsts big = c;   // products past 2^64
        big.mult[0] = 0xfedcba9876543211ull;
        big.mult[1] = 0x8000000000000005ull;
        big.mult[2] = 0xc000000000000003ull;
        check(rows(big, tok, older, newer) == rows_of(big, tok, newer, older), "the products wrap modulo 2^64");
    }
    {
        bool masked = false;   // the rows a mask of the vocabulary would give: another function
        const uint64_t bigram = ((uint64_t) tok * c.mult[0]) ^ ((uint64_t) newer * c.mult[1]);
        for (int h = 0; h < k::HEADS_PER_NGRAM; ++h)
            masked = masked || r[(size_t) h] == (uint32_t) ((bigram & (c.vocab[h] - 1)) + c.offset[h]);
        check(!masked, "each head's row a remainder of its vocabulary, not a mask");
    }
    check(rows(c, tok, older, eos) == rows_of(c, tok, eos, eos) &&
              rows_of(c, tok, eos, eos) != rows_of(c, tok, eos, older),
          "an EOS predecessor cuts the older one to EOS too");
    check(rows(c, tok, eos, newer) == rows_of(c, tok, newer, eos), "an EOS two back: the newest predecessor kept");
    check(rows(c, tok, older, -1) == rows_of(c, tok, eos, eos) &&
              rows(c, tok, -1, newer) == rows_of(c, tok, newer, eos),
          "a missing predecessor (-1) cuts as EOS does");
    check(rows(c, tok, 0, 0) == rows_of(c, tok, 0, 0) && rows_of(c, tok, 0, 0) != rows_of(c, tok, eos, eos),
          "token 0 is a token");
    check(rows(c, eos, older, newer) == rows_of(c, eos, newer, older), "the token's own EOS cuts nothing");
    {
        const int32_t toks[3] = {tok, newer, eos};
        const int32_t prev[3 * (k::NGRAM_SIZE - 1)] = {older, newer, -1, eos, 5, 0};
        Rows all(3 * k::PLE_N_HEADS);
        k::ngram_rows(toks, prev, 3, c, all.data());
        bool own = true;
        for (int i = 0; i < 3; ++i) {
            const Rows one = rows(c, toks[i], prev[2 * i], prev[2 * i + 1]);
            own = own && Rows(all.begin() + i * k::PLE_N_HEADS, all.begin() + (i + 1) * k::PLE_N_HEADS) == one;
        }
        check(own, "a batch's tokens each with their own predecessors");
    }
    {
        bool sums = c.offset[0] == 0;
        for (int h = 1; h < k::PLE_N_HEADS; ++h) sums = sums && c.offset[h] == c.offset[h - 1] + c.vocab[h - 1];
        check(sums, "the artifact's offsets: the running sum of its vocabularies");
    }
    std::printf("ngram_rows_test: %s\n", g_fail ? "FAILED" : "all rules hold");
    return g_fail ? 1 : 0;
}
