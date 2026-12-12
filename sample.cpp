// Generate a uniform sample of full outer-ring jobs for GPU timing.
// Do all rank selection before the timed phase. Rank sampling is with replacement.
#include "fold.hpp"
#include <fstream>
#include <numeric>
#include <random>

namespace {
using namespace folding;

template<int N> void sample(int count,unsigned threads,U64 seed,const std::string &path,bool verify) {
    constexpr int K=N-2;
    Square<K> inner;
    Square<N> outer;
    auto seeds=inner.seeds();
    std::vector<U64> sizes(seeds.size());
    std::atomic<size_t> next{0};
    auto run=[&](size_t n,auto work) {
        next=0;
        std::vector<std::thread> workers;
        for (unsigned t=0;t<threads;t++) workers.emplace_back([&] {
            Border<K> middle(inner);
            Border<N> finish(outer);
            for (;;) {
                size_t i=next++;
                if (i>=n) break;
                work(i,middle,finish);
            }
        });
        for (auto &worker:workers) worker.join();
    };
    if (path=="-") {
        run(seeds.size(),[&](size_t i,auto &m,auto &){sizes[i]=m.solve(seeds[i].cycle);});
    } else {
        std::ifstream in(path);
        for (auto &value:sizes)
            if (!(in>>value)) throw std::runtime_error("incomplete center counts");
    }
    U64 weighted=0;
    for (size_t i=0;i<sizes.size();i++) weighted+=sizes[i]*seeds[i].weight*K*K;
    if (weighted!=(K==6?123912532224ULL:129950723279272ULL))
        throw std::runtime_error("incorrect inner count");
    std::vector<U64> ends(sizes.size());
    std::partial_sum(sizes.begin(),sizes.end(),ends.begin());
    std::mt19937_64 random(seed);
    std::uniform_int_distribution<U64> draw(0,ends.back()-1);
    std::vector<U64> ranks(count);
    for (auto &r:ranks) r=draw(random);
    std::vector<typename Square<N>::Job> jobs(count);
    std::vector<Wide> totals(count);
    auto save=[&](size_t i,size_t j,const auto &cycle) {
        std::copy(cycle.begin(),cycle.end(),jobs[i].cycle.begin());
        jobs[i].weight=seeds[j].weight;
    };
    if constexpr (N==8) {
        // Many draws land in the same subtree. Walk each such subtree
        // once, collecting the requested ranks in their original order.
        std::vector<size_t> sorted(count);
        std::iota(sorted.begin(),sorted.end(),0);
        std::sort(sorted.begin(),sorted.end(),[&](auto a,auto b){return ranks[a]<ranks[b];});
        auto lower=[&](U64 target) {
            return std::lower_bound(sorted.begin(),sorted.end(),target,
                                    [&](size_t i,U64 v){return ranks[i]<v;});
        };
        run(seeds.size(),[&](size_t j,auto &middle,auto &) {
            U64 rank=ends[j]-sizes[j];
            auto it=lower(rank),stop=lower(ends[j]);
            if (it==stop) return;
            middle.choose_orientation(seeds[j].cycle);
            auto visit=[&](const auto &cycle) {
                while (it!=stop && ranks[*it]==rank) save(*it++,j,cycle);
                ++rank;
                return it==stop;
            };
            inner.generate(middle.c,Square<K>::M,K*K,visit);
            if (it!=stop) throw std::logic_error("inconsistent sample ranks");
        });
    } else {
        run(count,[&](size_t i,auto &middle,auto &) {
            size_t j=std::upper_bound(ends.begin(),ends.end(),ranks[i])-ends.begin();
            middle.choose_orientation(seeds[j].cycle);
            select_cycle<Square<K>::M>(middle,ranks[i]-(ends[j]-sizes[j]));
            save(i,j,middle.c);
        });
    }
    if (verify) run(count,[&](size_t i,auto &,auto &finish) {
        totals[i]=Wide(finish.solve(jobs[i].cycle))*jobs[i].weight*N*N;
    });
    std::cerr<<"n="<<N<<" population="<<ends.back()<<" sample="<<count<<" seed="<<seed;
    if (verify) std::cerr<<" reference="<<decimal(std::accumulate(totals.begin(),totals.end(),Wide(0)));
    std::cerr<<"\n";
    // Successor lists have one byte per entry, encoded in hex.
    const char *hex="0123456789abcdef";
    for (auto &j:jobs) {
        std::cout<<j.weight<<' ';
        for (int i=0;i<K*K;i++) {
            int h=j.cycle[i]; std::cout<<hex[h>>4]<<hex[h&15];
        }
        std::cout<<'\n';
    }
}
} // namespace
int main(int argc,char **argv) try {
    if (argc<5 || argc>7) throw std::invalid_argument(
        "usage: sample N count threads seed [center-counts-file|-] [--check]");
    int n=std::stoi(argv[1]),count=std::stoi(argv[2]),threads=std::stoi(argv[3]);
    if (count<1 || threads<1 || threads>256 || (n!=8 && n!=9))
        throw std::invalid_argument("expected N=8 or 9, positive count and 1..256 threads");
    auto seed=std::stoull(argv[4]);
    std::string path=argc>=6?argv[5]:"-";
    if (argc==7 && std::string(argv[6])!="--check") throw std::invalid_argument("expected --check");
    if (n==8) sample<8>(count,threads,seed,path,argc==7);
    else sample<9>(count,threads,seed,path,argc==7);
} catch (const std::exception &e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
