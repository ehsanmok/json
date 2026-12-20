// simdjson native benchmark - symmetric methodology with the json mojo
// bench:
//
//   - 3 warmup iterations + 100 measured iterations
//   - Three paths: parse_only (`dom::parser::parse`), parse_traverse
//     (parse + walk every node, accessing each leaf value), and
//     ondemand_find (`ondemand::parser::iterate` + `find_field(last_key)`)
//   - Reports min/avg/max wall time and min-time-derived throughput
//
// Throughput is computed from the *minimum* iteration time so it is
// directly comparable to the json mojo bench, which reports the same
// statistic (the simdjson community convention).
//
// Compile: g++ -O3 -std=c++17 -o bench_simdjson bench_simdjson.cpp \
//              -I$CONDA_PREFIX/include -L$CONDA_PREFIX/lib -lsimdjson

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include "simdjson.h"

// Walk the DOM, touching every leaf's value (string, number, bool).
// This mirrors what the mojo bench's `_walk_ref` does, so parse_traverse
// numbers on both sides measure the same kind of work.
static size_t traverse_element(simdjson::dom::element elem)
{
    size_t count = 1;
    switch (elem.type())
    {
    case simdjson::dom::element_type::ARRAY:
    {
        // Bind before range-for so the temporary simdjson_result<array>
        // does not dangle in C++17.
        simdjson::dom::array arr = elem.get_array().value();
        for (auto child : arr)
        {
            count += traverse_element(child);
        }
        break;
    }
    case simdjson::dom::element_type::OBJECT:
    {
        simdjson::dom::object obj = elem.get_object().value();
        for (auto [key, value] : obj)
        {
            (void)key;
            count += traverse_element(value);
        }
        break;
    }
    case simdjson::dom::element_type::STRING:
        (void)elem.get_string().value();
        break;
    case simdjson::dom::element_type::INT64:
        (void)elem.get_int64().value();
        break;
    case simdjson::dom::element_type::UINT64:
        (void)elem.get_uint64().value();
        break;
    case simdjson::dom::element_type::DOUBLE:
        (void)elem.get_double().value();
        break;
    case simdjson::dom::element_type::BOOL:
        (void)elem.get_bool().value();
        break;
    default:
        break;
    }
    return count;
}

struct Stats
{
    double min_ms;
    double avg_ms;
    double max_ms;
};

static Stats summarize(const std::vector<double> &times)
{
    Stats s{times[0], 0.0, times[0]};
    for (double t : times)
    {
        s.min_ms = std::min(s.min_ms, t);
        s.max_ms = std::max(s.max_ms, t);
        s.avg_ms += t;
    }
    s.avg_ms /= static_cast<double>(times.size());
    return s;
}

static void print_row(const char *label,
                      const Stats &s,
                      size_t file_size)
{
    double throughput = (file_size / 1e9) / (s.min_ms / 1000.0);
    std::cout << "  " << label
              << ": min " << s.min_ms << " ms"
              << " | avg " << s.avg_ms << " ms"
              << " | max " << s.max_ms << " ms"
              << " | " << throughput << " GB/s (min-based)"
              << std::endl;
}

int main(int argc, char *argv[])
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <json_file>" << std::endl;
        return 1;
    }

    std::string filepath = argv[1];
    simdjson::padded_string json_padded;
    auto load_err = simdjson::padded_string::load(filepath).get(json_padded);
    if (load_err)
    {
        std::cerr << "Error: Cannot load file " << filepath << ": "
                  << simdjson::error_message(load_err) << std::endl;
        return 1;
    }
    size_t file_size = json_padded.size();

    std::cout << "\n--- simdjson native (C++, "
              << simdjson::get_active_implementation()->name() << ") ---"
              << std::endl;
    std::cout << "File: " << filepath << std::endl;
    std::cout << "Size: " << file_size << " bytes ("
              << (file_size / 1024.0) << " KB)" << std::endl;
    std::cout << std::endl;

    // simdjson reuses one parser instance across iterations, which
    // amortizes its internal scratch buffer allocations.
    simdjson::dom::parser parser;
    simdjson::ondemand::parser od_parser;

    constexpr int num_warmup = 3;
    constexpr int num_iters = 100;

    // Discover the last top-level object key (if root is an object) so
    // `ondemand_find` matches `bench_cpu.mojo`'s selective extraction lane.
    std::string last_key;
    {
        simdjson::dom::element probe = parser.parse(json_padded).value();
        if (probe.type() == simdjson::dom::element_type::OBJECT)
        {
            simdjson::dom::object obj = probe.get_object().value();
            for (auto [k, v] : obj)
            {
                (void)v;
                last_key.assign(k.data(), k.size());
            }
        }
    }

    // Warmup (all paths).
    size_t od_acc = 0;
    for (int i = 0; i < num_warmup; i++)
    {
        auto doc = parser.parse(json_padded);
        (void)traverse_element(doc.value());
        if (!last_key.empty())
        {
            auto od = od_parser.iterate(json_padded);
            od_acc += od.find_field(last_key).raw_json().value().size();
        }
    }

    // ---- parse_only ----
    std::vector<double> parse_only_times;
    parse_only_times.reserve(num_iters);
    for (int i = 0; i < num_iters; i++)
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto doc = parser.parse(json_padded);
        // Touch the root tag so the optimizer cannot elide the parse.
        volatile auto tag = doc.value().type();
        (void)tag;
        auto t1 = std::chrono::high_resolution_clock::now();
        parse_only_times.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    // ---- parse_traverse ----
    std::vector<double> parse_traverse_times;
    parse_traverse_times.reserve(num_iters);
    size_t total_nodes = 0;
    for (int i = 0; i < num_iters; i++)
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto doc = parser.parse(json_padded);
        total_nodes = traverse_element(doc.value());
        auto t1 = std::chrono::high_resolution_clock::now();
        parse_traverse_times.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    // ---- ondemand_find ----
    std::vector<double> ondemand_times;
    if (!last_key.empty())
    {
        ondemand_times.reserve(num_iters);
        for (int i = 0; i < num_iters; i++)
        {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto od = od_parser.iterate(json_padded);
            od_acc += od.find_field(last_key).raw_json().value().size();
            auto t1 = std::chrono::high_resolution_clock::now();
            ondemand_times.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    if (od_acc == 1)
    {
        std::cout << od_acc;
    }

    auto parse_only = summarize(parse_only_times);
    auto parse_traverse = summarize(parse_traverse_times);

    std::cout << "Iterations: " << num_iters
              << " (warmup " << num_warmup << ")" << std::endl;
    std::cout << "Nodes:      " << total_nodes << std::endl;
    std::cout << std::endl;

    print_row("parse_only    ", parse_only, file_size);
    print_row("parse_traverse", parse_traverse, file_size);
    if (!ondemand_times.empty())
    {
        auto od_stats = summarize(ondemand_times);
        print_row("ondemand_find ", od_stats, file_size);
    }
    std::cout << std::endl;

    return 0;
}
