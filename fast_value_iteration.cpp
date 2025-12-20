#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

#define SIZE 64

struct Distribution
{
    uint32_t printer;
    uint32_t array[SIZE];
};


double value_function(
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_printer_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_to_start,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> connection_offset,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printer_lens,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printers,
    py::array_t<double,    py::array::c_style | py::array::forcecast> distribution
) {

    if (vec_slots.ndim() != 1 ||
        vec_printer_slots.ndim() != 1 ||
        vec_to_start.ndim() != 1 ||
        connection_offset.ndim() != 1 ||
        edge_printer_lens.ndim() != 1 ||
        edge_printers.ndim() != 1 ||
        distribution.ndim() != 1)
    {
        throw std::runtime_error("All inputs must be 1D arrays");
    }

    const size_t V = vec_slots.size();
    const size_t E = edge_printer_lens.size();

    if (vec_printer_slots.size() != V ||
        vec_to_start.size() != V ||
        connection_offset.size() != E)
    {
        throw std::runtime_error("Vertex array size mismatch");
    }

    if (edge_printers.size() != E) {
        throw std::runtime_error("Edge array size mismatch");
    }

    auto slots            = vec_slots.unchecked<1>();
    auto printer_slots    = vec_printer_slots.unchecked<1>();
    auto to_start         = vec_to_start.unchecked<1>();
    auto offsets          = connection_offset.unchecked<1>();
    auto edge_lens        = edge_printer_lens.unchecked<1>();
    auto edge_prs         = edge_printers.unchecked<1>();
    auto dist             = distribution.unchecked<1>();

    double acc = 4.3;

    
    for (size_t v = 0; v < V; ++v) {
        uint32_t begin = offsets(v);
        uint32_t end   = offsets(v + 1);

        for (uint32_t ei = begin; ei < end; ++ei) {
            uint32_t len = edge_lens(ei);
            uint32_t pr  = edge_prs(ei);

            acc += double(len) * 0.1;
            acc += double(pr)  * 0.01;
        }

        if (v < dist.size()) {
            acc += dist(v);
        }
    }
    

    return acc;
}

PYBIND11_MODULE(fast_value_iteration, m) {
    m.doc() = "High-performance DAG MDP kernel";

    m.def(
        "value_function",
        &value_function,
        py::arg("vec_slots"),
        py::arg("vec_printer_slots"),
        py::arg("vec_to_start"),
        py::arg("connection_offset"),
        py::arg("edge_printer_lens"),
        py::arg("edge_printers"),
        py::arg("distribution"),
        "Compute function returning a double"
    );
}