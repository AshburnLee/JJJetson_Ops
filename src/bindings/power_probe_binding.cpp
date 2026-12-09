#include "power_probe.h"

#include <pybind11/pybind11.h>

#include <stdexcept>

namespace py = pybind11;

PYBIND11_MODULE(power_probe_me, m) {
    m.doc() = "Board power probe: INA3221 VDD_IN in milliwatts";

    m.def(
        "query_mw",
        []() {
            double mw = 0.0;
            if (power_probe_query_mw(&mw) != 0) {
                throw std::runtime_error("power_probe_query_mw failed");
            }
            return mw;
        },
        "Read VDD_IN milliwatts; raises if no ina3221");
}
