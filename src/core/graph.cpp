// graph.cpp - P11-D D10b capture/instantiate/replay (see graph.h).
// Rule followed from Strata src/core/graph.cpp: a captured graph is
// submitted only through the counted wrapper, and a failed capture is
// never retried more than once for the same shape - the run keeps the
// eager arm instead.
#include "graph.h"
#include "../cuda/graph_step.cuh"
#include "../cuda/gemv_quant.cuh"
#include "log.h"
#include <atomic>

namespace fnx {
    namespace gstep {

        bool capture(StepGraph& sg, cudaStream_t stream,
            const std::function<void()>& walk, std::string& err) {
            drop(sg);
            if (stream == nullptr) { err = "capture on null stream"; return false; }

            // ThreadLocal, not Global: same mode every existing capture here
            // uses and the one inline_step_graph_selftest proved on WDDM.
            cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (e != cudaSuccess) {
                err = std::string("begin capture: ") + cudaGetErrorString(e);
                cudaGetLastError();
                sg.refused = true;
                return false;
            }
            fnx::cuda::step_capture_begin();
            walk();
            fnx::cuda::step_capture_end();
            // Any error the walk swallowed must abort the capture: check it.
            if (cudaError_t pending = cudaGetLastError(); pending != cudaSuccess) {
                cudaStreamEndCapture(stream, &sg.graph); // close the scope
                if (sg.graph) { cudaGraphDestroy(sg.graph); sg.graph = nullptr; }
                err = std::string("walk error: ") + cudaGetErrorString(pending);
                sg.refused = true;
                return false;
            }
            e = cudaStreamEndCapture(stream, &sg.graph);
            if (e != cudaSuccess || !sg.graph) {
                if (sg.graph) { cudaGraphDestroy(sg.graph); sg.graph = nullptr; }
                err = std::string("end capture: ") + cudaGetErrorString(e);
                cudaGetLastError();
                sg.refused = true;
                return false;
            }
            size_t n = 0;
            if (cudaGraphGetNodes(sg.graph, nullptr, &n) != cudaSuccess) n = 0;
            sg.nodes = n;
            e = cudaGraphInstantiate(&sg.exec, sg.graph, nullptr, nullptr, 0);
            if (e != cudaSuccess) {
                cudaGraphDestroy(sg.graph); sg.graph = nullptr;
                err = std::string("instantiate: ") + cudaGetErrorString(e);
                cudaGetLastError();
                sg.refused = true;
                return false;
            }
            // Strata graph.cpp uploads once before first launch (WDDM: the
            // lazy load rides on the first replay). Not fatal on failure.
            if (cudaGraphUpload(sg.exec, stream) != cudaSuccess) cudaGetLastError();
            return true;
        }

        bool replay(const StepGraph& sg, cudaStream_t stream, std::string& err) {
            if (!sg.exec) { err = "replay: no exec"; return false; }
            if (cudaError_t e = fnx::cuda::graph_launch(sg.exec, stream); e != cudaSuccess) {
                err = std::string("graph_launch: ") + cudaGetErrorString(e);
                cudaGetLastError();
                return false;
            }
            return true;
        }

        void drop(StepGraph& sg) {
            if (sg.exec) { cudaGraphExecDestroy(sg.exec); sg.exec = nullptr; }
            if (sg.graph) { cudaGraphDestroy(sg.graph); sg.graph = nullptr; }
            sg.nodes = 0;
        }

    } // namespace gstep
} // namespace fnx
