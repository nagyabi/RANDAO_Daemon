#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <iostream>
#include <memory_resource>
#include <bit>
#include <queue>

namespace py = pybind11;

using U32View = pybind11::detail::unchecked_reference<uint32_t, 1>;
using F64View = pybind11::detail::unchecked_reference<double, 1>;


#define SIZE 128


struct Distribution
{
    uint32_t printer;
    double array[SIZE];

    void move(uint32_t new_printer, uint32_t printer_len, double sacrifice);
    //void max(const Distribution& other);
};

void Distribution::move(uint32_t new_printer, uint32_t printer_len, double sacrifice)
{
    printer = new_printer + (1 << printer_len) * printer;
    for (int i = 0; i < SIZE; i++)
    {
        array[i] = array[i] - sacrifice;
    }
}

void max_dists(double a[SIZE], double const b[SIZE])
{
    // Given 2 distributions with monotonically growing a, b
    // determined by a[X] and b[Y] where X, Y are independent
    // uniform prob. variables, we copy their maximum distribution to a
    // Note that we approximate it so it has length SIZE
    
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
    
    i = 0;
    double weighted_avg = 0.0;
    uint32_t weights = 0;
    for (int k = 0; k < 2 * SIZE; k++)
    {
        if (weights + probs[k] >= (double)SIZE)
        {
            a[i++] = (weighted_avg + (double)(SIZE - weights) * values[k]) / (double)SIZE;
            weights = weights + probs[k] - (double)SIZE; // this must be smaller than SIZE, because probs[k] <= SIZE and that the prev weights < SIZE
            weighted_avg = (double)weights * values[k];
        }
        else
        {
            weights += probs[k];
            weighted_avg += (double)probs[k] * values[k];
        }
    }
    // i must be SIZE
}

double average(const double array[SIZE])
{
    double result = 0.0;
    for (int i = 0; i < SIZE; i++)
    {
        result += array[i];
    }
    return result / (double)SIZE;
}

void max_unknown(const double dist[SIZE], double values[SIZE])
{
    for (int i = 0; i < SIZE; i++)
    {
        double result = dist[i] * (double)i;
        for (int j = i; j < SIZE; j++)
        {
            result += (dist[i] > dist[j] ? dist[i] : dist[j]);
        }
        values[i] = result / (double)SIZE;

        //values[i] = values[i - 1] + (dist[i] - dist[i - 1]) * ((double)i) * unit;
        /*
        if (dist[i] + 0.00001< dist[i - 1])
        {
            printf("ERROR 4\n");
            exit(1);
        }
        if (values[i] + 0.001 < dist[i])
        {
            printf("ERROR 7\n");
            std::cout << "i: " << i << " values[i]: " << values[i] << " dist[i]: " << dist[i] << "\n";
            exit(1);
        }*/
    }
}

void apply_max_unknown(double known[SIZE], const double unknown[SIZE], const double y_vals[SIZE])
{
    // SLOW
    /*
    for (int i = 0; i < SIZE; i++)
    {
        double result = 0.0;
        for (int j = 0; j < SIZE; j++)
        {
            result += (known[i] > unknown[j] ? known[i] : unknown[j]);
        }
        known[i] = result / (double)SIZE;
    }
    return;
    */
    /*

    for (int a = 1; a < SIZE; a++)
    {
        if (known[a] < known[a - 1] || unknown[a] < unknown[a - 1] || y_vals[a] < y_vals[a - 1])
        {
            printf("ERROR 5\n");
            exit(1);
        }
        if (unknown[a] > y_vals[a] + 0.000001)
        {
            printf("ERROR 6 a: %d\n", a);
            std::cout << "a: " << a << " unknown: " << unknown[a] << " y_vals: " << y_vals[a] << "\n";
            exit(1);
        }
    }
    */
    
    int i = -1;

    for (int j = 0; j < SIZE; j++)
    {
        while(i + 1 < SIZE && unknown[i + 1] <= known[j])
        {
            i++;
        }

        double prev = known[j];

        if (i == -1)
        {
            known[j] = y_vals[0];
        }
        else if (i + 1 < SIZE)
        {
            double dx = unknown[i + 1] - unknown[i];
            if (dx < 1e-12) { 
                known[j] = y_vals[i];
            } else {
                double slope = (y_vals[i + 1] - y_vals[i]) / dx;
                known[j] = y_vals[i] + slope * (known[j] - unknown[i]);
            }
            //known[j] = y_vals[i] + (y_vals[i + 1] - y_vals[i]) / (unknown[i + 1] - unknown[i]) * (known[j] - unknown[i]);
        }
        else
        {
            known[j] = y_vals[i] + known[j] - unknown[i];
        }

        // TODO DELETE
        //known[j] = known[j] > prev ? known[j] : prev; // numerical instabilities
        //if (known[j] < prev)
        //{
        //    std::cout << i << " " << j << " " << known[j]  << " prev: " << prev <<"\n";
        //    printf("ERROR 1\n");
        //    exit(1);
        //}
    }
    
}

void max_same(double a[SIZE], const double b[SIZE])
{
    for (int i = 0; i < SIZE; i++)
    {
        if (b[i] > a[i])
        {
            a[i] = b[i];
        }
    }
}


void max_const(double array[SIZE], double element)
{
    for (int i = 0; i < SIZE; i++)
    {
        if (element > array[i])
        {
            array[i] = element;
        }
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

struct DistWithCounter{
    uint32_t count;
    double array[SIZE];
};

struct MaxAccumulator{
    std::vector<DistWithCounter> dists;
    void append(const Distribution& dist);
    void max(double result[]);
};

void MaxAccumulator::append(const Distribution& dist)
{
    DistWithCounter act;
    act.count = 0;
    for (int i = 0; i < SIZE; i++)
    {
        act.array[i] = dist.array[i];
    }
    while (dists.size() && dists.back().count == act.count)
    {
        max_dists(act.array, dists.back().array);
        dists.pop_back();
        act.count++;
    }
    dists.push_back(act);
}

void MaxAccumulator::max(double result[])
{
    for (int i = 0; i < SIZE; i++)
    {
        result[i] = dists[0].array[i];
    }
    for (size_t t = 1; t < dists.size(); t++)
    {
        max_dists(result, dists[t].array);
    }
}

struct Cursor {
    uint32_t printer;
    uint32_t edge_idx;
    uint32_t pos;
};

struct CursorCmp {
    bool operator()(const Cursor& a, const Cursor& b) const {
        return a.printer > b.printer;
    }
};

using MergeHeap = std::priority_queue<
    Cursor,
    std::vector<Cursor>,
    CursorCmp
>;


double value_function(
    uint32_t attack_string,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_printer_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_to_start,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> connection_offset,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_node,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printer_lens,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printers,
    py::array_t<double,   py::array::c_style | py::array::forcecast> distribution,
    bool use_sac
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

    uint32_t slot_0 = slots[V - 1];

    std::vector<int> refcount(V, 0);
    for (size_t e = 0; e < E; e++)
    {
        refcount[edge_to_vert[e]]++;
    }
    std::vector<VecCache*> vertex_cache(V, nullptr);
    //std::cout << "V=" << V << std::endl;
    
    Distribution base_dist;
    base_dist.printer = 0;
    for (int i = 0; i < SIZE; i++)
    {
        base_dist.array[i] = dist(i);
    }
    
    

    for (size_t v = 0; v < V; v++)
    {
        //std::cout << "v=" << v << "\n";
        uint32_t slot = slots(v);
        uint32_t printer_slot = printer_slots(v);
        
        uint32_t begin = to_start(v);
        uint32_t end;
        if (v + 1 < V)
        {
            end = to_start(v + 1);
        }
        else
        {
            end = (uint32_t)E;
        }

        
        std::pmr::monotonic_buffer_resource arena;

        std::vector<EdgeCache> edge_caches;
        
        if (begin == end)
        {
            vertex_cache[v] = new VecCache();
            vertex_cache[v]->dists.push_back(base_dist);
            continue;
        }
        /*
        if (begin >= end)
        {
            printf("ERROR 2\n");
            std::cout << "v: " << v <<  " begin: "  << begin << " end: " << end << "\n";
            exit(1);
        }
        */
        
        edge_caches.reserve(end - begin);

        

        //std::cout << begin << " -> " << end << "\n";
        for (uint32_t off_idx = begin; off_idx < end; off_idx++)
        {
            uint32_t e = offsets(off_idx);
            uint32_t v_to = edge_to_vert(e);
            //std::cout << "v_to: " << v_to << "\n";
            const VecCache& vec_to_cache = *(vertex_cache[v_to]);

            // CREATE THE EDGE CACHE FOR 'e'
            edge_caches.emplace_back(&arena);
            EdgeCache& ec = edge_caches.back();

            uint32_t new_printer_slot = printer_slots(v_to);
            
            uint32_t printer = edge_prs(e);
            uint32_t printer_len = edge_lens(e);
            //std::cout << "e: "<< e << " printer: " << printer << " printer_len: " << printer_len << "\n";
            uint32_t ats_segment = attack_string >> (printer_slot - slot_0);
            ats_segment = (~ats_segment) % (1 << printer_len);
            double sacrifice = use_sac ? (double)(__builtin_popcount((~printer) & ats_segment)) : 0.0;
            //std::cout << "sac: " << sacrifice << "\n";

            if (vec_to_cache.dists.size())
            {
                bool known = true;
                if (new_printer_slot > slot)
                {
                    //std::cout << "INIT\n";
                    uint32_t printer_ = printer >> (slot - printer_slot);
                    uint32_t printer_len_ = printer_len - (slot - printer_slot);
                    uint32_t ats = attack_string >> (slot - slot_0);
                    //std::cout << "slot: " << slot << " slot_0: " << slot_0 << "\n";
                    //std::cout << "attack_string: " << attack_string << " ats: " << ats << " printer_: " << printer_ << " printer_len_: " << printer_len << "\n";
                    ats %= (1 << printer_len_);
                    known = (ats & printer_) == 0;
                }

                //std::cout << "known: " << (int)known << "\n";
                if(known)
                {
                    std::vector<uint32_t> known_indices;
                    MaxAccumulator accumulator; 

                    //std::cout << "SIZE: " << vec_to_cache.dists.size() << "\n";
                    for (uint32_t dist_idx = 0; dist_idx < vec_to_cache.dists.size(); dist_idx++)
                    {
                        uint32_t prev_printer = vec_to_cache.dists.at(dist_idx).printer;
                        uint32_t ats;
                        if(new_printer_slot > slot)
                        {
                            ats = attack_string >> (new_printer_slot - slot_0);
                        }
                        else
                        {
                            ats = attack_string >> (slot - slot_0);
                            prev_printer >>= (slot - new_printer_slot); // ?
                        }

                        if (prev_printer & ats)
                        {
                            // unlearning
                            //std::cout << "UNLEARNING\n";
                            accumulator.append(vec_to_cache.dists.at(dist_idx));
                        }
                        else
                        {
                            //std::cout << "LEARNING\n";
                            known_indices.push_back(dist_idx);
                        }

                    }

                    //std::cout << "known size=" << known_indices.size() << " vs " << vec_to_cache.dists.size() << std::endl;
                    //std::cout << "acc size: " << accumulator.dists.size() << "\n";
                    if (accumulator.dists.size())
                    {
                        double unknown_dist[SIZE];
                        accumulator.max(unknown_dist);
                        double values[SIZE];
                        max_unknown(unknown_dist, values);

                        //std::cout << "FR KNOWN_INDICES: " << known_indices.size() << "\n";
                        if (known_indices.size())
                        {
                            ec.dists.reserve(known_indices.size());
                            for (const uint32_t known_idx : known_indices)
                            {
                                ec.dists.push_back(vec_to_cache.dists.at(known_idx));
                                Distribution& dist = ec.dists.back();
                                apply_max_unknown(dist.array, unknown_dist, values);
                                //std::cout << "printer: " << printer << " printer_len: " << printer_len << " sac: " << sacrifice << "\n";
                                dist.move(printer, printer_len, sacrifice);
                            }
                        }
                        else
                        {
                            double avg = average(unknown_dist);
                            ec.const_min = avg - sacrifice;
                        }
                    }
                    else
                    {
                        ec.dists.reserve(vec_to_cache.dists.size());
                        for (uint32_t dist_idx = 0; dist_idx < vec_to_cache.dists.size(); dist_idx++)
                        {
                            ec.dists.push_back(vec_to_cache.dists.at(dist_idx));
                            ec.dists.back().move(printer, printer_len, sacrifice);
                        }
                    }
                    

                    
                }
                else
                {
                    MaxAccumulator accumulator;
                    //std::cout << "NOTHING KNOWN\n";
                    for (uint32_t idx = 0; idx < vec_to_cache.dists.size(); idx++)
                    {
                        accumulator.append(vec_to_cache.dists.at(idx));
                    }
                    double unknown_dist[SIZE];
                    accumulator.max(unknown_dist);
                    double avg = average(unknown_dist);
                    ec.const_min = avg - sacrifice;
                } 
            }
            else
            {
                ec.const_min = vec_to_cache.const_min - sacrifice;
            }

            refcount[v_to]--;
            if (refcount[v_to] <= 0)
            {
                delete vertex_cache[v_to];
            }

        }

        // USE ALL THE CACHE STORED PREVIOUSLY FOR ALL 'e'

        vertex_cache[v] = new VecCache();
        //std::cout << "ADDING: " << v << "\n";
        VecCache& curr_ver_cache = *(vertex_cache[v]);
        MergeHeap heap;

        for (uint32_t i = 0; i < edge_caches.size(); i++)
        {
            EdgeCache& curr_edge_cache = edge_caches[i];
            if (curr_edge_cache.dists.empty())
            {
                curr_ver_cache.const_min = curr_edge_cache.const_min > curr_ver_cache.const_min ? curr_edge_cache.const_min : curr_ver_cache.const_min;
            }
            else
            {
                heap.push({curr_edge_cache.dists[0].printer, i, 0});
                //std::cout << "PUSHING: " << curr_edge_cache.dists[0].printer << "\n";
            }
        }

        while (!heap.empty())
        {
            Cursor cur = heap.top();
            heap.pop();

            if (curr_ver_cache.dists.empty() || curr_ver_cache.dists.back().printer < cur.printer)
            {
                //std::cout << "APPENDING NEW: " << cur.printer << "\n";
                curr_ver_cache.dists.push_back(edge_caches[cur.edge_idx].dists.at(cur.pos));
            }
            else
            {
                // TODO: DELETE
                /*
                if (edge_caches[cur.edge_idx].dists.at(cur.pos).printer != curr_ver_cache.dists.back().printer || curr_ver_cache.dists.back().printer != cur.printer)
                {
                    printf("ERROR 3\n");
                    exit(1);
                }
                    */
                //std::cout << "MERGING: " << cur.printer << "\n";
                Distribution& latest = curr_ver_cache.dists.back();
                max_same(latest.array, edge_caches[cur.edge_idx].dists.at(cur.pos).array);
            }


            cur.pos++;
            if (cur.pos < edge_caches[cur.edge_idx].dists.size())
            {
                cur.printer = edge_caches[cur.edge_idx].dists[cur.pos].printer;
                heap.push(cur);
            }
        }

        for (uint32_t i = 0; i < curr_ver_cache.dists.size(); i++)
        {
            max_const(curr_ver_cache.dists[i].array, curr_ver_cache.const_min);
        }
    }

    //std::cout << "Vertex cache size: " << vertex_cache.size() << std::endl;
    VecCache& latest = *(vertex_cache.back());

    if (!latest.dists.size())
    {
        double result = latest.const_min;
        delete vertex_cache.back();
        //printf("CONST MIN\n");
        return result;
    }

    MaxAccumulator final_accum;

    //std::cout << "FINAL SIZE: " << latest.dists.size() << "\n";
    for (uint32_t i = 0; i < latest.dists.size(); i++)
    {
        final_accum.append(latest.dists[i]);
    }

    double final_dist[SIZE];
    final_accum.max(final_dist);
    double final_avg = average(final_dist);

    delete vertex_cache.back();
    return final_avg;    
}



uint32_t infer_fast(
    uint32_t attack_string,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_printer_slots,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> vec_to_start,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> connection_offset,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_node,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printer_lens,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> edge_printers,
    py::array_t<double,   py::array::c_style | py::array::forcecast> distribution,
    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> data,
    bool use_sac
) {

    if (vec_slots.ndim() != 1 ||
        vec_printer_slots.ndim() != 1 ||
        vec_to_start.ndim() != 1 ||
        connection_offset.ndim() != 1 ||
        edge_printer_lens.ndim() != 1 ||
        edge_printers.ndim() != 1 ||
        distribution.ndim() != 1 ||
        edge_node.ndim() != 1 ||
        data.ndim() != 1)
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
    U32View indexes         = data.unchecked<1>();

    uint32_t slot_0 = slots[V - 1];

    std::vector<int> refcount(V, 0);
    for (size_t e = 0; e < E; e++)
    {
        refcount[edge_to_vert[e]]++;
    }
    std::vector<VecCache*> vertex_cache(V, nullptr);
    std::vector<VecCache> edge_caches(E);
    //edge_cache.reserve(E);
    //std::cout << "V=" << V << std::endl;
    
    Distribution base_dist;
    base_dist.printer = 0;
    for (int i = 0; i < SIZE; i++)
    {
        base_dist.array[i] = dist(i);
    }

    for (size_t v = 0; v < V; v++)
    {
        //std::cout << "v=" << v << "\n";
        uint32_t slot = slots(v);
        uint32_t printer_slot = printer_slots(v);
        
        uint32_t begin = to_start(v);
        uint32_t end;
        if (v + 1 < V)
        {
            end = to_start(v + 1);
        }
        else
        {
            end = (uint32_t)E;
        }
        
        if (begin == end)
        {
            vertex_cache[v] = new VecCache();
            vertex_cache[v]->dists.push_back(base_dist);
            continue;
        }

        for (uint32_t off_idx = begin; off_idx < end; off_idx++)
        {
            uint32_t e = offsets(off_idx);
            uint32_t v_to = edge_to_vert(e);
            const VecCache& vec_to_cache = *(vertex_cache[v_to]);

            // CREATE THE EDGE CACHE FOR 'e'
            VecCache& ec = edge_caches[e];

            uint32_t new_printer_slot = printer_slots(v_to);
            
            uint32_t printer = edge_prs(e);
            uint32_t printer_len = edge_lens(e);
            uint32_t ats_segment = attack_string >> (printer_slot - slot_0);
            ats_segment = (~ats_segment) % (1 << printer_len);
            double sacrifice = use_sac ? (double)(__builtin_popcount((~printer) & ats_segment)) : 0.0;

            if (vec_to_cache.dists.size())
            {
                bool known = true;
                if (new_printer_slot > slot)
                {
                    //std::cout << "INIT\n";
                    uint32_t printer_ = printer >> (slot - printer_slot);
                    uint32_t printer_len_ = printer_len - (slot - printer_slot);
                    uint32_t ats = attack_string >> (slot - slot_0);
                    ats %= (1 << printer_len_);
                    known = (ats & printer_) == 0;
                }

                if(known)
                {
                    std::vector<uint32_t> known_indices;
                    MaxAccumulator accumulator; 

                    for (uint32_t dist_idx = 0; dist_idx < vec_to_cache.dists.size(); dist_idx++)
                    {
                        uint32_t prev_printer = vec_to_cache.dists.at(dist_idx).printer;
                        uint32_t ats;
                        if(new_printer_slot > slot)
                        {
                            ats = attack_string >> (new_printer_slot - slot_0);
                        }
                        else
                        {
                            ats = attack_string >> (slot - slot_0);
                            prev_printer >>= (slot - new_printer_slot); // ?
                        }

                        if (prev_printer & ats)
                        {
                            accumulator.append(vec_to_cache.dists.at(dist_idx));
                        }
                        else
                        {
                            known_indices.push_back(dist_idx);
                        }

                    }

                    if (accumulator.dists.size())
                    {
                        double unknown_dist[SIZE];
                        accumulator.max(unknown_dist);
                        double values[SIZE];
                        max_unknown(unknown_dist, values);

                        if (known_indices.size())
                        {
                            ec.dists.reserve(known_indices.size());
                            for (const uint32_t known_idx : known_indices)
                            {
                                ec.dists.push_back(vec_to_cache.dists.at(known_idx));
                                Distribution& dist = ec.dists.back();
                                apply_max_unknown(dist.array, unknown_dist, values);
                                dist.move(printer, printer_len, sacrifice);
                            }
                        }
                        else
                        {
                            double avg = average(unknown_dist);
                            ec.const_min = avg - sacrifice;
                        }
                    }
                    else
                    {
                        ec.dists.reserve(vec_to_cache.dists.size());
                        for (uint32_t dist_idx = 0; dist_idx < vec_to_cache.dists.size(); dist_idx++)
                        {
                            ec.dists.push_back(vec_to_cache.dists.at(dist_idx));
                            ec.dists.back().move(printer, printer_len, sacrifice);
                        }
                    }
                    

                    
                }
                else
                {
                    MaxAccumulator accumulator;
                    for (uint32_t idx = 0; idx < vec_to_cache.dists.size(); idx++)
                    {
                        accumulator.append(vec_to_cache.dists.at(idx));
                    }
                    double unknown_dist[SIZE];
                    accumulator.max(unknown_dist);
                    double avg = average(unknown_dist);
                    ec.const_min = avg - sacrifice;
                } 
            }
            else
            {
                ec.const_min = vec_to_cache.const_min - sacrifice;
            }

            refcount[v_to]--;
            if (refcount[v_to] <= 0)
            {
                delete vertex_cache[v_to];
            }

        }

        // USE ALL THE CACHE STORED PREVIOUSLY FOR ALL 'e'

        vertex_cache[v] = new VecCache();
        VecCache& curr_ver_cache = *(vertex_cache[v]);
        MergeHeap heap;

        for (uint32_t off_idx = begin; off_idx < end; off_idx++)
        {
            uint32_t e = offsets(off_idx);
            VecCache& curr_edge_cache = edge_caches[e];
            if (curr_edge_cache.dists.empty())
            {
                curr_ver_cache.const_min = curr_edge_cache.const_min > curr_ver_cache.const_min ? curr_edge_cache.const_min : curr_ver_cache.const_min;
            }
            else
            {
                heap.push({curr_edge_cache.dists[0].printer, e, 0});
            }
        }

        while (!heap.empty())
        {
            Cursor cur = heap.top();
            heap.pop();

            if (curr_ver_cache.dists.empty() || curr_ver_cache.dists.back().printer < cur.printer)
            {
                curr_ver_cache.dists.push_back(edge_caches[cur.edge_idx].dists.at(cur.pos));
            }
            else
            {
                Distribution& latest = curr_ver_cache.dists.back();
                max_same(latest.array, edge_caches[cur.edge_idx].dists.at(cur.pos).array);
            }


            cur.pos++;
            if (cur.pos < edge_caches[cur.edge_idx].dists.size())
            {
                cur.printer = edge_caches[cur.edge_idx].dists[cur.pos].printer;
                heap.push(cur);
            }
        }

        for (uint32_t i = 0; i < curr_ver_cache.dists.size(); i++)
        {
            max_const(curr_ver_cache.dists[i].array, curr_ver_cache.const_min);
        }
    }

    uint32_t printer = 0;
    uint32_t printer_len = 0;


    VecCache* latest = vertex_cache.back();
    delete latest;

    uint32_t current_vertex = (uint32_t)V - 1;
    while (true)
    {
        uint32_t begin = to_start(current_vertex);
        uint32_t end;
        if (current_vertex + 1 < V)
        {
            end = to_start(current_vertex + 1);
        }
        else
        {
            end = (uint32_t)E;
        }

        if (begin == end)
        {
            break;
        }


        double best_edge_value =  -std::numeric_limits<double>::infinity();
        uint32_t choice;
        for (uint32_t off_idx = begin; off_idx < end; off_idx++)
        {
            uint32_t e = offsets(off_idx);
            uint32_t v_to = edge_to_vert(e);
        
            VecCache& current_edge_cache = edge_caches[e];

            double edge_value = current_edge_cache.const_min;
            for (uint32_t i = 0; i < current_edge_cache.dists.size(); i++)
            {
                uint32_t curr_printer = printer + current_edge_cache.dists[i].printer * (1 << printer_len);
                uint32_t index = indexes(curr_printer);
                // TODO: DELETE
                if (index >= SIZE)
                {
                    printf("ERROR 77\n");
                    exit(1);
                }
                if (edge_value < current_edge_cache.dists[i].array[index])
                    edge_value = current_edge_cache.dists[i].array[index];
            }

            if (best_edge_value < edge_value)
            {
                best_edge_value = edge_value;
                choice = e;
            }

        }

        bool any = false;
        for (uint32_t off_idx = begin; off_idx < end; off_idx++)
        {
            uint32_t e = offsets(off_idx);
            if (e != choice)
                continue;
            any = true;
            uint32_t v_to = edge_to_vert(e);
            current_vertex = v_to;

            printer += edge_prs(e) * (1 << printer_len);
            printer_len += edge_lens(e);
            break;
        }

        if (!any)
        {
            printf("ERROR 78\n");
            exit(1);
        }

    }
    return printer;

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
        py::arg("use_sac"),
        "Value iteration of an attack string"
    );


    m.def(
        "infer_fast",
        &infer_fast,
        py::arg("attack_string"),
        py::arg("vec_slots"),
        py::arg("vec_printer_slots"),
        py::arg("vec_to_start"),
        py::arg("connection_offset"),
        py::arg("edge_node"),
        py::arg("edge_printer_lens"),
        py::arg("edge_printers"),
        py::arg("distribution"),
        py::arg("use_sac"),
        py::arg("data"),
        "Value iteration of an attack string"
    );
}