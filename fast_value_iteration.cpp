#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <iostream>
#include <memory_resource>

namespace py = pybind11;

using U32View = pybind11::detail::unchecked_reference<uint32_t, 1>;
using F64View = pybind11::detail::unchecked_reference<double, 1>;


#define SIZE 64


struct Distribution
{
    uint32_t printer;
    double array[SIZE];

    Distribution move(uint32_t new_printer, uint32_t printer_len, double sacrifice);
    //void max(const Distribution& other);
};

Distribution Distribution::move(uint32_t new_printer, uint32_t printer_len, double sacrifice)
{
    Distribution result;
    result.printer = new_printer + (1 << printer_len) * printer;
    for (int i = 0; i < SIZE; i++)
    {
        result.array[i] = array[i] - sacrifice;
    }
    return result;
}

void max_dists(double a[SIZE], double b[SIZE])
{
    int i = 0;
    int j = 0;
    
    uint32_t probs[2 * SIZE];
    double values[2 * SIZE];


    while (i < SIZE && j < SIZE)
    {
        if (a[i] > b[j])
        {
            probs[i + j] = i;
            values[i + j] = b[j];
            j++;
        }
        else
        {
            probs[i + j] = j;
            values[i + j] = a[i];
            i++;
        }
    }
    while(i < SIZE)
    {
        values[i + j] = a[i];
        probs[i + j] = j;
        i++;
    }
    while(j < SIZE)
    {
        values[i + j] = b[j];
        probs[i + j] = i;
        j++;
    }
    
}

using EdgeDists = std::pmr::vector<Distribution>;
using VecDists = std::vector<Distribution>;

struct VecCache{
    VecDists dists;
    double const_min = -std::numeric_limits<double>::infinity();
};

struct EdgeCache{
    EdgeDists dists;
    double const_min = -std::numeric_limits<double>::infinity();

    EdgeCache(std::pmr::memory_resource* mr) : dists(mr) {}
    EdgeCache(std::pmr::memory_resource* mr, double const_min) : dists(mr), const_min(const_min) {}
};

double value_function(
    uint32_t attack_string,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_printer_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_to_start,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> connection_offset,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_node,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printer_lens,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printers,
    py::array_t<double,   py::array::c_style | py::array::forcecast> distribution
) {

    if (vec_slots.ndim() != 1 ||
        vec_printer_slots.ndim() != 1 ||
        vec_to_start.ndim() != 1 ||
        connection_offset.ndim() != 1 ||
        edge_printer_lens.ndim() != 1 ||
        edge_printers.ndim() != 1 ||
        distribution.ndim() != 1 ||
        edge_node.ndim() != 1)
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

    if (edge_printers.size() != E || edge_node.size() != E) {
        throw std::runtime_error("Edge array size mismatch");
    }

    if (distribution.size() != SIZE) {
         throw std::runtime_error("Distribution array size mismatch");
    }

    U32View slots            = vec_slots.unchecked<1>();
    U32View printer_slots    = vec_printer_slots.unchecked<1>();
    U32View to_start         = vec_to_start.unchecked<1>();
    U32View offsets          = connection_offset.unchecked<1>();
    U32View edge_to_vert     = edge_node.unchecked<1>();
    U32View edge_lens        = edge_printer_lens.unchecked<1>();
    U32View edge_prs         = edge_printers.unchecked<1>();
    F64View dist             = distribution.unchecked<1>();

    uint32_t slot_0 = slots[0];

    std::vector<int> refcount(V, 0);
    for (size_t e = 0; e < E; e++)
    {
        refcount[edge_to_vert[e]]++;
    }
    std::vector<VecDists*> vertex_cache(V, nullptr);
    
    Distribution base_dist;
    base_dist.printer = 0;
    for (int i = 0; i < SIZE; i++)
    {
        base_dist.array[i] = dist(i);
    }
    
    vertex_cache[0] = new VecDists(1, base_dist);

    for (size_t v = 1; v < V; v++)
    {
        int32_t begin = to_start(v);
        int32_t end;
        if (v + 1 < V)
        {
            end = to_start(v + 1);
        }
        else
        {
            end = (int32_t)E - 1;
        }
        
        std::pmr::monotonic_buffer_resource arena;

        std::vector<EdgeCache> edge_caches;
        edge_caches.reserve(end - begin);

        for (int32_t off_idx = begin; off_idx < end; off_idx++)
        {
            int32_t e = offsets(off_idx);
            // CREATE THE EDGE CACHE FOR 'e'
            edge_caches.emplace_back(&arena);
            EdgeCache& ec = edge_caches.back();
            
        }

        // USE ALL THE CACHE STORED PREVIOUSLY FOR ALL 'e'

        // KILL CACHE FOR EDGES
    }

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
        py::arg("attack_string"),
        py::arg("vec_slots"),
        py::arg("vec_printer_slots"),
        py::arg("vec_to_start"),
        py::arg("connection_offset"),
        py::arg("edge_node"),
        py::arg("edge_printer_lens"),
        py::arg("edge_printers"),
        py::arg("distribution"),
        "Compute function returning a double"
    );
}