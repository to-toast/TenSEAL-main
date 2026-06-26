#include "openfhe.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;

namespace {

using DenseMatrix = std::vector<std::vector<double>>;

Plaintext Encode(const CryptoContext<DCRTPoly>& cc, const std::vector<double>& values, size_t batchSize) {
    std::vector<double> padded(batchSize, 0.0);
    for (size_t i = 0; i < values.size(); ++i) {
        padded[i] = values[i];
    }
    return cc->MakeCKKSPackedPlaintext(padded);
}

std::vector<double> DecryptReal(
    const CryptoContext<DCRTPoly>& cc,
    const PrivateKey<DCRTPoly>& sk,
    const Ciphertext<DCRTPoly>& ciphertext,
    size_t length) {
    Plaintext result;
    cc->Decrypt(sk, ciphertext, &result);
    result->SetLength(length);
    auto values = result->GetRealPackedValue();
    values.resize(length);
    return values;
}

Ciphertext<DCRTPoly> PackedLinear(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& input,
    const DenseMatrix& weights,
    const std::vector<double>& bias,
    size_t inputSize,
    size_t outputSize,
    size_t batchSize) {
    if (weights.size() != outputSize || bias.size() != outputSize) {
        throw std::runtime_error("PackedLinear shape mismatch.");
    }

    Ciphertext<DCRTPoly> output;
    bool initialized = false;

    for (size_t out = 0; out < outputSize; ++out) {
        if (weights[out].size() != inputSize) {
            throw std::runtime_error("PackedLinear row shape mismatch.");
        }

        std::vector<double> mask(batchSize, 0.0);
        for (size_t i = 0; i < inputSize; ++i) {
            mask[i] = weights[out][i];
        }

        auto dotSlots = cc->EvalMult(input, Encode(cc, mask, batchSize));
        auto summed = cc->EvalSum(dotSlots, static_cast<uint32_t>(batchSize));

        std::vector<double> placement(batchSize, 0.0);
        placement[out] = 1.0;
        auto placed = cc->EvalMult(summed, Encode(cc, placement, batchSize));

        std::vector<double> biasVector(batchSize, 0.0);
        biasVector[out] = bias[out];
        auto biasPlaintext = Encode(cc, biasVector, batchSize);
        placed = cc->EvalAdd(placed, biasPlaintext);

        if (!initialized) {
            output = placed;
            initialized = true;
        } else {
            output = cc->EvalAdd(output, placed);
        }
    }

    return output;
}

std::vector<double> PlainLinear(
    const std::vector<double>& input,
    const DenseMatrix& weights,
    const std::vector<double>& bias) {
    std::vector<double> output(weights.size(), 0.0);
    for (size_t row = 0; row < weights.size(); ++row) {
        output[row] = bias[row];
        for (size_t col = 0; col < input.size(); ++col) {
            output[row] += weights[row][col] * input[col];
        }
    }
    return output;
}

double Rmse(const std::vector<double>& actual, const std::vector<double>& expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error("RMSE shape mismatch.");
    }
    double accum = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double diff = actual[i] - expected[i];
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(actual.size()));
}

void PrintVector(const std::string& label, const std::vector<double>& values) {
    std::cout << label << ": [";
    for (size_t i = 0; i < values.size(); ++i) {
        std::cout << std::setprecision(10) << values[i];
        if (i + 1 < values.size()) {
            std::cout << ", ";
        }
    }
    std::cout << "]\n";
}

}  // namespace

int main() {
    constexpr size_t batchSize = 8;
    constexpr size_t inputSize = 8;
    constexpr size_t hiddenSize = 2;
    constexpr size_t outputSize = 2;

    CCParams<CryptoContextCKKSRNS> parameters;
    SecretKeyDist secretKeyDist = UNIFORM_TERNARY;
    parameters.SetSecretKeyDist(secretKeyDist);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 13);
    parameters.SetBatchSize(batchSize);

#if NATIVEINT == 128
    ScalingTechnique rescaleTech = FIXEDAUTO;
    uint32_t scaleModSize = 78;
    uint32_t firstModSize = 89;
#else
    ScalingTechnique rescaleTech = FLEXIBLEAUTO;
    uint32_t scaleModSize = 59;
    uint32_t firstModSize = 60;
#endif

    parameters.SetScalingTechnique(rescaleTech);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetFirstModSize(firstModSize);

    std::vector<uint32_t> levelBudget = {4, 4};
    uint32_t levelsAvailableAfterBootstrap = 10;
    uint32_t depth = levelsAvailableAfterBootstrap + FHECKKSRNS::GetBootstrapDepth(levelBudget, secretKeyDist);
    parameters.SetMultiplicativeDepth(depth);

    auto cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    std::cout << "ring_dimension: " << cc->GetRingDimension() << "\n";
    std::cout << "batch_size: " << batchSize << "\n";
    std::cout << "multiplicative_depth: " << depth << "\n";

    cc->EvalBootstrapSetup(levelBudget, {0, 0}, batchSize);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalSumKeyGen(keys.secretKey);
    cc->EvalBootstrapKeyGen(keys.secretKey, batchSize);

    std::vector<double> x = {0.10, -0.20, 0.05, 0.30, -0.40, 0.15, 0.25, -0.05};
    DenseMatrix w1 = {
        {0.40, -0.20, 0.10, 0.05, -0.15, 0.30, 0.20, -0.10},
        {-0.25, 0.35, -0.05, 0.20, 0.10, -0.30, 0.15, 0.05},
    };
    std::vector<double> b1 = {0.03, -0.02};
    DenseMatrix w2 = {
        {0.70, -0.40},
        {-0.30, 0.60},
    };
    std::vector<double> b2 = {0.01, -0.04};

    auto y1Plain = PlainLinear(x, w1, b1);
    for (double& value : y1Plain) {
        value = value * value;
    }
    auto y2Plain = PlainLinear(y1Plain, w2, b2);

    auto encrypted = cc->Encrypt(keys.publicKey, Encode(cc, x, batchSize));
    auto hidden = PackedLinear(cc, encrypted, w1, b1, inputSize, hiddenSize, batchSize);
    auto activated = cc->EvalMult(hidden, hidden);
    auto refreshed = cc->EvalBootstrap(activated);
    auto logits = PackedLinear(cc, refreshed, w2, b2, hiddenSize, outputSize, batchSize);

    auto decrypted = DecryptReal(cc, keys.secretKey, logits, outputSize);

    PrintVector("expected", y2Plain);
    PrintVector("actual", decrypted);
    std::cout << "rmse: " << std::setprecision(10) << Rmse(decrypted, y2Plain) << "\n";
    std::cout << "levels_remaining_after_bootstrap: "
              << depth - refreshed->GetLevel() - (refreshed->GetNoiseScaleDeg() - 1) << "\n";

    cc->ClearStaticMapsAndVectors();
    return 0;
}
