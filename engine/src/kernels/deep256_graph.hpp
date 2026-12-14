#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace deep256 {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "topk graph: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}
template<class Launch>
cudaGraphExec_t capture(Launch launch, unsigned nq, unsigned stride, bool split, bool sample) {
    cudaStream_t stream;
    cudaGraph_t graph;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch(stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaStreamDestroy(stream));
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
    int kernels = 0, clears = 0;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeMemset) ++clears;
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        check(cudaGraphKernelNodeGetParams(node, &p));
        if (split && (p.gridDim.x != (stride + 2047) / 2048 || p.gridDim.y != nq || p.blockDim.x != 256)) {
            std::fprintf(stderr, "wrong split topology\n");
            std::exit(1);
        }
        ++kernels;
    }
    std::printf("dispatch rows=%u split=%d sample=%d kernels=%d clears=%d\n", nq, split, sample, kernels, clears);
    if (kernels != (split ? 6 : sample ? 2 : 1) || clears != int(split)) {
        std::fprintf(stderr, "topk dispatch mismatch\n");
        std::exit(1);
    }
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec, graph, 0ULL));
    check(cudaGraphDestroy(graph));
    return exec;
}
inline bool enabled(const char* var) {
    const char* v = std::getenv(var);
    return v && std::atoi(v) == 1;
}
}  // namespace deep256
