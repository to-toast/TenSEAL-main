#include "generated_square_x1_case.h"
#include "openfhe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;

namespace {

constexpr size_t kBatchSize = 16384;

Plaintext Encode(const CryptoContext<DCRTPoly>& cc, const std::vector<double>& values) {
    std::vector<double> padded(kBatchSize, 0.0);
    if (values.size() > padded.size()) {
        throw std::runtime_error("Cannot encode vector larger than batch size.");
    }
    std::copy(values.begin(), values.end(), padded.begin());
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

std::vector<double> BaseMask(double value = 1.0) {
    std::vector<double> mask(kBatchSize, 0.0);
    for (size_t window = 0; window < square_x1_case::kWindows; ++window) {
        mask[window * square_x1_case::kWindowSize] = value;
    }
    return mask;
}

Ciphertext<DCRTPoly> EncryptedConvChannel(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& encIm2col,
    size_t outChannel) {
    std::vector<double> kernelMask(kBatchSize, 0.0);
    for (size_t window = 0; window < square_x1_case::kWindows; ++window) {
        const size_t base = window * square_x1_case::kWindowSize;
        for (size_t offset = 0; offset < square_x1_case::kWindowSize; ++offset) {
            kernelMask[base + offset] =
                square_x1_case::kConv1Weight[outChannel * square_x1_case::kWindowSize + offset];
        }
    }

    auto weighted = cc->EvalMult(encIm2col, Encode(cc, kernelMask));
    auto accumulated = weighted;
    for (int offset = 1; offset < static_cast<int>(square_x1_case::kWindowSize); ++offset) {
        accumulated = cc->EvalAdd(accumulated, cc->EvalRotate(weighted, offset));
    }

    auto baseOnly = cc->EvalMult(accumulated, Encode(cc, BaseMask()));
    auto biasPlaintext = Encode(cc, BaseMask(square_x1_case::kConv1Bias[outChannel]));
    return cc->EvalAdd(baseOnly, biasPlaintext);
}

Ciphertext<DCRTPoly> EncryptedFc1(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<Ciphertext<DCRTPoly>>& convSquared) {
    Ciphertext<DCRTPoly> hidden;
    bool initialized = false;

    for (size_t hiddenIndex = 0; hiddenIndex < square_x1_case::kHiddenSize; ++hiddenIndex) {
        Ciphertext<DCRTPoly> dotTerms;
        bool dotInitialized = false;

        for (size_t outChannel = 0; outChannel < square_x1_case::kConvOutChannels; ++outChannel) {
            std::vector<double> mask(kBatchSize, 0.0);
            for (size_t window = 0; window < square_x1_case::kWindows; ++window) {
                const size_t activationIndex = outChannel * square_x1_case::kWindows + window;
                const size_t sparseSlot = window * square_x1_case::kWindowSize;
                mask[sparseSlot] =
                    square_x1_case::kFc1Weight[hiddenIndex * square_x1_case::kConvActivations + activationIndex];
            }
            auto term = cc->EvalMult(convSquared[outChannel], Encode(cc, mask));
            if (!dotInitialized) {
                dotTerms = term;
                dotInitialized = true;
            } else {
                dotTerms = cc->EvalAdd(dotTerms, term);
            }
        }

        auto summed = cc->EvalSum(dotTerms, static_cast<uint32_t>(kBatchSize));
        std::vector<double> placement(kBatchSize, 0.0);
        placement[hiddenIndex] = 1.0;
        auto placed = cc->EvalMult(summed, Encode(cc, placement));

        std::vector<double> bias(kBatchSize, 0.0);
        bias[hiddenIndex] = square_x1_case::kFc1Bias[hiddenIndex];
        auto biasPlaintext = Encode(cc, bias);
        placed = cc->EvalAdd(placed, biasPlaintext);

        if (!initialized) {
            hidden = placed;
            initialized = true;
        } else {
            hidden = cc->EvalAdd(hidden, placed);
        }
    }

    return hidden;
}

Ciphertext<DCRTPoly> EncryptedFc2(const CryptoContext<DCRTPoly>& cc, const Ciphertext<DCRTPoly>& hiddenSquared) {
    Ciphertext<DCRTPoly> logits;
    bool initialized = false;

    for (size_t logit = 0; logit < square_x1_case::kLogits; ++logit) {
        std::vector<double> mask(kBatchSize, 0.0);
        for (size_t hidden = 0; hidden < square_x1_case::kHiddenSize; ++hidden) {
            mask[hidden] = square_x1_case::kFc2Weight[logit * square_x1_case::kHiddenSize + hidden];
        }
        auto weighted = cc->EvalMult(hiddenSquared, Encode(cc, mask));
        auto summed = cc->EvalSum(weighted, static_cast<uint32_t>(kBatchSize));

        std::vector<double> placement(kBatchSize, 0.0);
        placement[logit] = 1.0;
        auto placed = cc->EvalMult(summed, Encode(cc, placement));

        std::vector<double> bias(kBatchSize, 0.0);
        bias[logit] = square_x1_case::kFc2Bias[logit];
        auto biasPlaintext = Encode(cc, bias);
        placed = cc->EvalAdd(placed, biasPlaintext);

        if (!initialized) {
            logits = placed;
            initialized = true;
        } else {
            logits = cc->EvalAdd(logits, placed);
        }
    }

    return logits;
}

double Rmse(const std::vector<double>& actual) {
    double accum = 0.0;
    for (size_t i = 0; i < square_x1_case::kLogits; ++i) {
        const double diff = actual[i] - square_x1_case::kExpectedLogits[i];
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(square_x1_case::kLogits));
}

size_t Argmax(const std::vector<double>& values) {
    return static_cast<size_t>(std::distance(values.begin(), std::max_element(values.begin(), values.end())));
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
    const auto experimentStart = std::chrono::steady_clock::now();

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 15);
    parameters.SetBatchSize(kBatchSize);
    parameters.SetMultiplicativeDepth(8);

#if NATIVEINT == 128
    parameters.SetScalingTechnique(FIXEDAUTO);
    parameters.SetScalingModSize(78);
    parameters.SetFirstModSize(89);
#else
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetScalingModSize(50);
    parameters.SetFirstModSize(60);
#endif

    auto cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);

    std::vector<int32_t> rotations;
    for (int i = 1; i < static_cast<int>(square_x1_case::kWindowSize); ++i) {
        rotations.push_back(i);
    }

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, rotations);
    cc->EvalSumKeyGen(keys.secretKey);

    std::cout << "experiment: openfhe_square_x1_e2e\n";
    std::cout << "dataset_index: " << square_x1_case::kDatasetIndex << "\n";
    std::cout << "label: " << square_x1_case::kLabel << "\n";
    std::cout << "plain_prediction: " << square_x1_case::kPlainPrediction << "\n";
    std::cout << "ring_dimension: " << cc->GetRingDimension() << "\n";
    std::cout << "batch_size: " << kBatchSize << "\n";

    std::vector<double> im2col(square_x1_case::kInputIm2col.begin(), square_x1_case::kInputIm2col.end());
    const auto encryptionStart = std::chrono::steady_clock::now();
    auto encIm2col = cc->Encrypt(keys.publicKey, Encode(cc, im2col));
    const auto encryptionEnd = std::chrono::steady_clock::now();

    std::vector<Ciphertext<DCRTPoly>> convSquared;
    convSquared.reserve(square_x1_case::kConvOutChannels);
    const auto convStart = std::chrono::steady_clock::now();
    for (size_t outChannel = 0; outChannel < square_x1_case::kConvOutChannels; ++outChannel) {
        auto conv = EncryptedConvChannel(cc, encIm2col, outChannel);
        convSquared.push_back(cc->EvalMult(conv, conv));
        std::cout << "conv_channel_done: " << outChannel << "\n";
    }
    const auto convEnd = std::chrono::steady_clock::now();

    const auto fc1Start = std::chrono::steady_clock::now();
    auto hidden = EncryptedFc1(cc, convSquared);
    auto hiddenSquared = cc->EvalMult(hidden, hidden);
    const auto fc1End = std::chrono::steady_clock::now();

    const auto fc2Start = std::chrono::steady_clock::now();
    auto logits = EncryptedFc2(cc, hiddenSquared);
    const auto fc2End = std::chrono::steady_clock::now();

    const auto decryptStart = std::chrono::steady_clock::now();
    auto actual = DecryptReal(cc, keys.secretKey, logits, square_x1_case::kLogits);
    const auto decryptEnd = std::chrono::steady_clock::now();

    const double rmse = Rmse(actual);
    const size_t encryptedPrediction = Argmax(actual);
    std::vector<double> expected(square_x1_case::kExpectedLogits.begin(), square_x1_case::kExpectedLogits.end());
    PrintVector("expected_logits", expected);
    PrintVector("encrypted_logits", actual);
    std::cout << "encrypted_prediction: " << encryptedPrediction << "\n";
    std::cout << "prediction_match: " << (encryptedPrediction == square_x1_case::kPlainPrediction ? 1 : 0) << "\n";
    std::cout << "rmse: " << std::setprecision(10) << rmse << "\n";

    auto seconds = [](auto start, auto end) {
        return std::chrono::duration<double>(end - start).count();
    };
    const auto experimentEnd = std::chrono::steady_clock::now();
    std::cout << "encrypt_seconds: " << seconds(encryptionStart, encryptionEnd) << "\n";
    std::cout << "conv_square_seconds: " << seconds(convStart, convEnd) << "\n";
    std::cout << "fc1_square_seconds: " << seconds(fc1Start, fc1End) << "\n";
    std::cout << "fc2_seconds: " << seconds(fc2Start, fc2End) << "\n";
    std::cout << "decrypt_seconds: " << seconds(decryptStart, decryptEnd) << "\n";
    std::cout << "total_seconds: " << seconds(experimentStart, experimentEnd) << "\n";

    cc->ClearStaticMapsAndVectors();
    return encryptedPrediction == square_x1_case::kPlainPrediction ? 0 : 2;
}
