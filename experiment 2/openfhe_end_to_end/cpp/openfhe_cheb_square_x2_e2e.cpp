#include "generated_cheb_square_x2_case.h"
#include "openfhe.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;

namespace {

constexpr size_t kConv2GroupSize = 4;
constexpr size_t kConv2GroupCount = cheb_square_x2_case::kConv2OutChannels / kConv2GroupSize;
constexpr size_t kConv2PackedBlockSize = 256;
constexpr size_t kFc1HiddenBlockSize = 8;
constexpr size_t kFc1HiddenBlockCount = cheb_square_x2_case::kHiddenSize / kFc1HiddenBlockSize;
constexpr size_t kFc1ReplicaStride = 2048;
constexpr uint32_t kFc1SumLength = 1024;

int32_t NormalizeRotation(int32_t shift) {
    const int32_t batch = static_cast<int32_t>(cheb_square_x2_case::kBatchSize);
    const int32_t half = batch / 2;
    while (shift > half) {
        shift -= batch;
    }
    while (shift <= -half) {
        shift += batch;
    }
    return shift;
}

Ciphertext<DCRTPoly> Rotate(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ciphertext,
    int32_t shift) {
    const int32_t normalized = NormalizeRotation(shift);
    return normalized == 0 ? ciphertext : cc->EvalRotate(ciphertext, normalized);
}

void AddRotation(std::vector<int32_t>& rotations, int32_t shift) {
    const int32_t normalized = NormalizeRotation(shift);
    if (normalized != 0) {
        rotations.push_back(normalized);
    }
}

Plaintext Encode(const CryptoContext<DCRTPoly>& cc, const std::vector<double>& values) {
    std::vector<double> padded(cheb_square_x2_case::kBatchSize, 0.0);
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

std::vector<double> Conv1DenseMask(double value = 1.0) {
    std::vector<double> mask(cheb_square_x2_case::kBatchSize, 0.0);
    for (size_t slot = 0; slot < cheb_square_x2_case::kConv1Windows; ++slot) {
        mask[slot] = value;
    }
    return mask;
}

Ciphertext<DCRTPoly> EncryptedConv1Channel(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& encIm2col,
    size_t outChannel) {
    Ciphertext<DCRTPoly> acc;
    bool initialized = false;

    for (size_t offset = 0; offset < cheb_square_x2_case::kConv1WindowSize; ++offset) {
        auto aligned = offset == 0 ? encIm2col : cc->EvalRotate(encIm2col, static_cast<int32_t>(offset * cheb_square_x2_case::kConv1Windows));
        std::vector<double> mask(cheb_square_x2_case::kBatchSize, 0.0);
        const double weight = cheb_square_x2_case::kConv1Weight[outChannel * cheb_square_x2_case::kConv1WindowSize + offset];
        for (size_t slot = 0; slot < cheb_square_x2_case::kConv1Windows; ++slot) {
            mask[slot] = weight;
        }
        auto term = cc->EvalMult(aligned, Encode(cc, mask));
        if (!initialized) {
            acc = term;
            initialized = true;
        } else {
            acc = cc->EvalAdd(acc, term);
        }
    }

    auto biasPlaintext = Encode(cc, Conv1DenseMask(cheb_square_x2_case::kConv1Bias[outChannel]));
    return cc->EvalAdd(acc, biasPlaintext);
}

int Conv2Delta(size_t ky, size_t kx) {
    return (static_cast<int>(ky) - 1) * 16 + (static_cast<int>(kx) - 1);
}

bool Conv2Valid(size_t window, size_t ky, size_t kx) {
    const size_t oy = window / 7;
    const size_t ox = window % 7;
    const int iy = static_cast<int>(oy * 2 + ky) - 1;
    const int ix = static_cast<int>(ox * 2 + kx) - 1;
    return 0 <= iy && iy < 16 && 0 <= ix && ix < 16;
}

void AddTo(
    const CryptoContext<DCRTPoly>& cc,
    Ciphertext<DCRTPoly>& acc,
    bool& initialized,
    const Ciphertext<DCRTPoly>& term) {
    if (!initialized) {
        acc = term;
        initialized = true;
    } else {
        acc = cc->EvalAdd(acc, term);
    }
}

struct PrecomputedMasks {
    std::vector<std::vector<Plaintext>> conv2GroupMasks;
    std::vector<Plaintext> conv2GroupBias;
    std::vector<std::vector<Plaintext>> fc1BlockMasks;
    std::vector<std::vector<Plaintext>> fc1PlacementMasks;
    std::vector<Plaintext> fc1BiasMasks;
};

PrecomputedMasks PrecomputeMasks(const CryptoContext<DCRTPoly>& cc) {
    PrecomputedMasks masks;
    masks.conv2GroupMasks.resize(kConv2GroupCount);
    masks.conv2GroupBias.resize(kConv2GroupCount);
    for (size_t group = 0; group < kConv2GroupCount; ++group) {
        masks.conv2GroupMasks[group].reserve(cheb_square_x2_case::kConv1OutChannels *
                                             cheb_square_x2_case::kConv2Kernel *
                                             cheb_square_x2_case::kConv2Kernel);
        for (size_t inChannel = 0; inChannel < cheb_square_x2_case::kConv1OutChannels; ++inChannel) {
            for (size_t ky = 0; ky < cheb_square_x2_case::kConv2Kernel; ++ky) {
                for (size_t kx = 0; kx < cheb_square_x2_case::kConv2Kernel; ++kx) {
                    std::vector<double> mask(cheb_square_x2_case::kBatchSize, 0.0);
                    for (size_t localOut = 0; localOut < kConv2GroupSize; ++localOut) {
                        const size_t outChannel = group * kConv2GroupSize + localOut;
                        const size_t channelBase = localOut * kConv2PackedBlockSize;
                        const size_t weightIndex =
                            (((outChannel * cheb_square_x2_case::kConv1OutChannels + inChannel) *
                                  cheb_square_x2_case::kConv2Kernel +
                              ky) *
                                 cheb_square_x2_case::kConv2Kernel) +
                            kx;
                        for (size_t window = 0; window < cheb_square_x2_case::kConv2Windows; ++window) {
                            if (Conv2Valid(window, ky, kx)) {
                                mask[channelBase + cheb_square_x2_case::kConv2TargetSlots[window]] =
                                    cheb_square_x2_case::kConv2Weight[weightIndex];
                            }
                        }
                    }
                    masks.conv2GroupMasks[group].push_back(Encode(cc, mask));
                }
            }
        }

        std::vector<double> bias(cheb_square_x2_case::kBatchSize, 0.0);
        for (size_t localOut = 0; localOut < kConv2GroupSize; ++localOut) {
            const size_t outChannel = group * kConv2GroupSize + localOut;
            const size_t channelBase = localOut * kConv2PackedBlockSize;
            for (size_t window = 0; window < cheb_square_x2_case::kConv2Windows; ++window) {
                bias[channelBase + cheb_square_x2_case::kConv2TargetSlots[window]] = cheb_square_x2_case::kConv2Bias[outChannel];
            }
        }
        masks.conv2GroupBias[group] = Encode(cc, bias);
    }

    masks.fc1BlockMasks.resize(kFc1HiddenBlockCount);
    masks.fc1PlacementMasks.resize(kFc1HiddenBlockCount);
    masks.fc1BiasMasks.resize(kFc1HiddenBlockCount);
    for (size_t hiddenBlock = 0; hiddenBlock < kFc1HiddenBlockCount; ++hiddenBlock) {
        masks.fc1BlockMasks[hiddenBlock].resize(kConv2GroupCount);
        for (size_t group = 0; group < kConv2GroupCount; ++group) {
            std::vector<double> mask(cheb_square_x2_case::kBatchSize, 0.0);
            for (size_t localHidden = 0; localHidden < kFc1HiddenBlockSize; ++localHidden) {
                const size_t hiddenIndex = hiddenBlock * kFc1HiddenBlockSize + localHidden;
                const size_t hiddenBase = localHidden * kFc1ReplicaStride;
                for (size_t localOut = 0; localOut < kConv2GroupSize; ++localOut) {
                    const size_t outChannel = group * kConv2GroupSize + localOut;
                    const size_t channelBase = localOut * kConv2PackedBlockSize;
                    for (size_t window = 0; window < cheb_square_x2_case::kConv2Windows; ++window) {
                        const size_t activationIndex = outChannel * cheb_square_x2_case::kConv2Windows + window;
                        mask[hiddenBase + channelBase + cheb_square_x2_case::kConv2TargetSlots[window]] =
                            cheb_square_x2_case::kFc1Weight[hiddenIndex * cheb_square_x2_case::kConv2Activations + activationIndex];
                    }
                }
            }
            masks.fc1BlockMasks[hiddenBlock][group] = Encode(cc, mask);
        }

        masks.fc1PlacementMasks[hiddenBlock].resize(kFc1HiddenBlockSize);
        std::vector<double> bias(cheb_square_x2_case::kBatchSize, 0.0);
        for (size_t localHidden = 0; localHidden < kFc1HiddenBlockSize; ++localHidden) {
            const size_t hiddenIndex = hiddenBlock * kFc1HiddenBlockSize + localHidden;
            std::vector<double> placement(cheb_square_x2_case::kBatchSize, 0.0);
            placement[hiddenIndex] = 1.0;
            masks.fc1PlacementMasks[hiddenBlock][localHidden] = Encode(cc, placement);
            bias[hiddenIndex] = cheb_square_x2_case::kFc1Bias[hiddenIndex];
        }
        masks.fc1BiasMasks[hiddenBlock] = Encode(cc, bias);
    }
    return masks;
}

Ciphertext<DCRTPoly> ReplicateByStride(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ciphertext,
    size_t count,
    size_t stride) {
    Ciphertext<DCRTPoly> replicated = ciphertext;
    bool initialized = true;
    for (size_t index = 1; index < count; ++index) {
        AddTo(cc, replicated, initialized, Rotate(cc, ciphertext, -static_cast<int32_t>(index * stride)));
    }
    return replicated;
}

std::vector<Ciphertext<DCRTPoly>> ReplicateConv1ForConv2(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<Ciphertext<DCRTPoly>>& act1Squared) {
    std::vector<Ciphertext<DCRTPoly>> replicated;
    replicated.reserve(cheb_square_x2_case::kConv1OutChannels);
    for (const auto& channel : act1Squared) {
        replicated.push_back(ReplicateByStride(cc, channel, kConv2GroupSize, kConv2PackedBlockSize));
    }
    return replicated;
}

Ciphertext<DCRTPoly> EncryptedConv2Group(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<Ciphertext<DCRTPoly>>& replicatedAct1,
    const PrecomputedMasks& masks,
    size_t group) {
    Ciphertext<DCRTPoly> acc;
    bool initialized = false;

    size_t maskIndex = 0;
    for (size_t inChannel = 0; inChannel < cheb_square_x2_case::kConv1OutChannels; ++inChannel) {
        for (size_t ky = 0; ky < cheb_square_x2_case::kConv2Kernel; ++ky) {
            for (size_t kx = 0; kx < cheb_square_x2_case::kConv2Kernel; ++kx) {
                const int delta = Conv2Delta(ky, kx);
                auto aligned = Rotate(cc, replicatedAct1[inChannel], delta);
                auto term = cc->EvalMult(aligned, masks.conv2GroupMasks[group][maskIndex]);
                AddTo(cc, acc, initialized, term);
                ++maskIndex;
            }
        }
    }

    auto bias = masks.conv2GroupBias[group];
    return cc->EvalAdd(acc, bias);
}

std::vector<Ciphertext<DCRTPoly>> ReplicateConv2ForFc1(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<Ciphertext<DCRTPoly>>& act2SquaredGroups) {
    std::vector<Ciphertext<DCRTPoly>> replicated;
    replicated.reserve(kConv2GroupCount);
    for (const auto& group : act2SquaredGroups) {
        replicated.push_back(ReplicateByStride(cc, group, kFc1HiddenBlockSize, kFc1ReplicaStride));
    }
    return replicated;
}

Ciphertext<DCRTPoly> EncryptedFc1PackedBsgs(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<Ciphertext<DCRTPoly>>& act2SquaredGroups,
    const PrecomputedMasks& masks) {
    Ciphertext<DCRTPoly> hidden;
    bool initialized = false;
    auto replicatedGroups = ReplicateConv2ForFc1(cc, act2SquaredGroups);

    for (size_t hiddenBlock = 0; hiddenBlock < kFc1HiddenBlockCount; ++hiddenBlock) {
        Ciphertext<DCRTPoly> weighted;
        bool weightedInitialized = false;
        for (size_t group = 0; group < kConv2GroupCount; ++group) {
            auto term = cc->EvalMult(replicatedGroups[group], masks.fc1BlockMasks[hiddenBlock][group]);
            AddTo(cc, weighted, weightedInitialized, term);
        }

        auto summed = cc->EvalSum(weighted, kFc1SumLength);
        Ciphertext<DCRTPoly> placedBlock;
        bool placedInitialized = false;
        for (size_t localHidden = 0; localHidden < kFc1HiddenBlockSize; ++localHidden) {
            const size_t hiddenIndex = hiddenBlock * kFc1HiddenBlockSize + localHidden;
            const size_t blockBase = localHidden * kFc1ReplicaStride;
            const int32_t shift = static_cast<int32_t>(blockBase) - static_cast<int32_t>(hiddenIndex);
            auto shifted = Rotate(cc, summed, shift);
            auto placed = cc->EvalMult(shifted, masks.fc1PlacementMasks[hiddenBlock][localHidden]);
            AddTo(cc, placedBlock, placedInitialized, placed);
        }
        auto bias = masks.fc1BiasMasks[hiddenBlock];
        placedBlock = cc->EvalAdd(placedBlock, bias);
        AddTo(cc, hidden, initialized, placedBlock);
    }
    return hidden;
}

Ciphertext<DCRTPoly> EncryptedFc2(const CryptoContext<DCRTPoly>& cc, const Ciphertext<DCRTPoly>& hiddenSquared) {
    Ciphertext<DCRTPoly> logits;
    bool initialized = false;
    for (size_t logit = 0; logit < cheb_square_x2_case::kLogits; ++logit) {
        std::vector<double> mask(cheb_square_x2_case::kBatchSize, 0.0);
        for (size_t hidden = 0; hidden < cheb_square_x2_case::kHiddenSize; ++hidden) {
            mask[hidden] = cheb_square_x2_case::kFc2Weight[logit * cheb_square_x2_case::kHiddenSize + hidden];
        }
        auto weighted = cc->EvalMult(hiddenSquared, Encode(cc, mask));
        auto summed = cc->EvalSum(weighted, static_cast<uint32_t>(cheb_square_x2_case::kBatchSize));
        std::vector<double> placement(cheb_square_x2_case::kBatchSize, 0.0);
        placement[logit] = 1.0;
        auto placed = cc->EvalMult(summed, Encode(cc, placement));
        std::vector<double> bias(cheb_square_x2_case::kBatchSize, 0.0);
        bias[logit] = cheb_square_x2_case::kFc2Bias[logit];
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

double Rmse(const std::vector<double>& actual, const std::vector<double>& expected) {
    double accum = 0.0;
    for (size_t i = 0; i < cheb_square_x2_case::kLogits; ++i) {
        const double diff = actual[i] - expected[i];
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(cheb_square_x2_case::kLogits));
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

struct Sample {
    int datasetIndex = 0;
    int label = 0;
    int plainPrediction = 0;
    std::vector<double> im2col;
    std::vector<double> expectedLogits;
};

std::vector<Sample> LoadSamples(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open sample data file: " + path);
    }

    size_t sampleCount = 0;
    input >> sampleCount;
    if (!input) {
        throw std::runtime_error("Cannot read sample count from: " + path);
    }

    std::vector<Sample> samples(sampleCount);
    for (size_t sampleIndex = 0; sampleIndex < sampleCount; ++sampleIndex) {
        auto& sample = samples[sampleIndex];
        input >> sample.datasetIndex >> sample.label >> sample.plainPrediction;
        sample.im2col.resize(cheb_square_x2_case::kConv1Windows * cheb_square_x2_case::kConv1WindowSize);
        sample.expectedLogits.resize(cheb_square_x2_case::kLogits);
        for (auto& value : sample.im2col) {
            input >> value;
        }
        for (auto& value : sample.expectedLogits) {
            input >> value;
        }
        if (!input) {
            throw std::runtime_error("Malformed sample data near sample " + std::to_string(sampleIndex));
        }
    }
    return samples;
}

}  // namespace

int main(int argc, char** argv) {
    const auto experimentStart = std::chrono::steady_clock::now();
    const std::string samplePath = argc > 1 ? argv[1] : "../generated_cheb_square_x2_samples.txt";
    const auto samples = LoadSamples(samplePath);

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 15);
    parameters.SetBatchSize(cheb_square_x2_case::kBatchSize);
    parameters.SetMultiplicativeDepth(14);

#if NATIVEINT == 128
    parameters.SetScalingTechnique(FIXEDAUTO);
    parameters.SetScalingModSize(78);
    parameters.SetFirstModSize(89);
#else
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetScalingModSize(40);
    parameters.SetFirstModSize(60);
#endif

    auto cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);

    std::vector<int32_t> rotations;
    for (int offset = 1; offset < static_cast<int>(cheb_square_x2_case::kConv1WindowSize); ++offset) {
        AddRotation(rotations, offset * static_cast<int>(cheb_square_x2_case::kConv1Windows));
    }
    for (size_t localOut = 1; localOut < kConv2GroupSize; ++localOut) {
        AddRotation(rotations, -static_cast<int32_t>(localOut * kConv2PackedBlockSize));
    }
    for (size_t ky = 0; ky < cheb_square_x2_case::kConv2Kernel; ++ky) {
        for (size_t kx = 0; kx < cheb_square_x2_case::kConv2Kernel; ++kx) {
            const int delta = Conv2Delta(ky, kx);
            AddRotation(rotations, delta);
        }
    }
    for (size_t localHidden = 1; localHidden < kFc1HiddenBlockSize; ++localHidden) {
        AddRotation(rotations, -static_cast<int32_t>(localHidden * kFc1ReplicaStride));
    }
    for (size_t hiddenBlock = 0; hiddenBlock < kFc1HiddenBlockCount; ++hiddenBlock) {
        for (size_t localHidden = 0; localHidden < kFc1HiddenBlockSize; ++localHidden) {
            const size_t hiddenIndex = hiddenBlock * kFc1HiddenBlockSize + localHidden;
            const size_t blockBase = localHidden * kFc1ReplicaStride;
            AddRotation(rotations, static_cast<int32_t>(blockBase) - static_cast<int32_t>(hiddenIndex));
        }
    }
    std::sort(rotations.begin(), rotations.end());
    rotations.erase(std::unique(rotations.begin(), rotations.end()), rotations.end());

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, rotations);
    cc->EvalSumKeyGen(keys.secretKey);
    auto precomputedMasks = PrecomputeMasks(cc);

    std::cout << "experiment: openfhe_cheb_square_x2_e2e\n";
    std::cout << "ring_dimension: " << cc->GetRingDimension() << "\n";
    std::cout << "batch_size: " << cheb_square_x2_case::kBatchSize << "\n";
    std::cout << "sample_count: " << samples.size() << "\n";
    std::cout << "rotation_keys: " << rotations.size() << "\n";

    auto seconds = [](auto start, auto end) {
        return std::chrono::duration<double>(end - start).count();
    };

    size_t matchCount = 0;
    for (size_t sampleIndex = 0; sampleIndex < samples.size(); ++sampleIndex) {
        const auto& sample = samples[sampleIndex];
        const auto sampleStart = std::chrono::steady_clock::now();

        std::cout << "sample_begin: " << sampleIndex << "\n";
        std::cout << "sample_local_index: " << sampleIndex << "\n";
        std::cout << "dataset_index: " << sample.datasetIndex << "\n";
        std::cout << "label: " << sample.label << "\n";
        std::cout << "plain_prediction: " << sample.plainPrediction << "\n";

        const auto encryptionStart = std::chrono::steady_clock::now();
        auto encIm2col = cc->Encrypt(keys.publicKey, Encode(cc, sample.im2col));
        const auto encryptionEnd = std::chrono::steady_clock::now();

        std::vector<Ciphertext<DCRTPoly>> act1Squared;
        act1Squared.reserve(cheb_square_x2_case::kConv1OutChannels);
        const auto conv1Start = std::chrono::steady_clock::now();
        for (size_t outChannel = 0; outChannel < cheb_square_x2_case::kConv1OutChannels; ++outChannel) {
            auto conv1 = EncryptedConv1Channel(cc, encIm2col, outChannel);
            auto conv1Squared = cc->EvalMult(conv1, conv1);
            auto conv1Cubed = cc->EvalMult(conv1Squared, conv1);
            auto cubicTerm = cc->EvalMult(
                conv1Cubed,
                4.0 * cheb_square_x2_case::kChebBeta * cheb_square_x2_case::kChebBeta * cheb_square_x2_case::kChebBeta);
            auto linearTerm = cc->EvalMult(conv1, -3.0 * cheb_square_x2_case::kChebBeta);
            act1Squared.push_back(cc->EvalAdd(cubicTerm, linearTerm));
        }
        const auto conv1End = std::chrono::steady_clock::now();

        const auto conv2Start = std::chrono::steady_clock::now();
        auto replicatedAct1 = ReplicateConv1ForConv2(cc, act1Squared);
        std::vector<Ciphertext<DCRTPoly>> act2SquaredGroups;
        act2SquaredGroups.reserve(kConv2GroupCount);
        for (size_t group = 0; group < kConv2GroupCount; ++group) {
            auto conv2Group = EncryptedConv2Group(cc, replicatedAct1, precomputedMasks, group);
            act2SquaredGroups.push_back(cc->EvalMult(conv2Group, conv2Group));
        }
        const auto conv2End = std::chrono::steady_clock::now();

        const auto fc1Start = std::chrono::steady_clock::now();
        auto hidden = EncryptedFc1PackedBsgs(cc, act2SquaredGroups, precomputedMasks);
        auto hiddenSquared = cc->EvalMult(hidden, hidden);
        const auto fc1End = std::chrono::steady_clock::now();

        const auto fc2Start = std::chrono::steady_clock::now();
        auto logits = EncryptedFc2(cc, hiddenSquared);
        const auto fc2End = std::chrono::steady_clock::now();

        const auto decryptStart = std::chrono::steady_clock::now();
        auto actual = DecryptReal(cc, keys.secretKey, logits, cheb_square_x2_case::kLogits);
        const auto decryptEnd = std::chrono::steady_clock::now();

        const double rmse = Rmse(actual, sample.expectedLogits);
        const size_t encryptedPrediction = Argmax(actual);
        const bool predictionMatch = encryptedPrediction == static_cast<size_t>(sample.plainPrediction);
        matchCount += predictionMatch ? 1 : 0;

        PrintVector("expected_logits", sample.expectedLogits);
        PrintVector("encrypted_logits", actual);
        std::cout << "encrypted_prediction: " << encryptedPrediction << "\n";
        std::cout << "prediction_match: " << (predictionMatch ? 1 : 0) << "\n";
        std::cout << "rmse: " << std::setprecision(10) << rmse << "\n";
        std::cout << "encrypt_seconds: " << seconds(encryptionStart, encryptionEnd) << "\n";
        std::cout << "conv1_square_seconds: " << seconds(conv1Start, conv1End) << "\n";
        std::cout << "conv2_square_seconds: " << seconds(conv2Start, conv2End) << "\n";
        std::cout << "fc1_square_seconds: " << seconds(fc1Start, fc1End) << "\n";
        std::cout << "fc2_seconds: " << seconds(fc2Start, fc2End) << "\n";
        std::cout << "decrypt_seconds: " << seconds(decryptStart, decryptEnd) << "\n";
        std::cout << "total_seconds: " << seconds(sampleStart, std::chrono::steady_clock::now()) << "\n";
        std::cout << "sample_end: " << sampleIndex << "\n";
    }

    const auto experimentEnd = std::chrono::steady_clock::now();
    std::cout << "batch_match_count: " << matchCount << "\n";
    std::cout << "batch_sample_count: " << samples.size() << "\n";
    std::cout << "batch_total_seconds: " << seconds(experimentStart, experimentEnd) << "\n";

    cc->ClearStaticMapsAndVectors();
    return matchCount == samples.size() ? 0 : 2;
}


