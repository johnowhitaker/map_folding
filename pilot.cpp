// Two-stage sampling of the cost of an exact sweep. Each sampled 7x7
// interior (6x6 for calibration) is counted through the entire final ring.
#include "fold.hpp"
#include <ctime>
#include <random>
#include <numeric>

namespace {
using namespace folding;

// select() uses the chosen orientation left in c by solve(). For every
// insertion we know the size of each child subtree, so we can follow the
// given rank without generating all earlier stacks.
template<int I,int N>
void select_cycle(Border<N> &solver,U64 rank) {
    using Board=Square<N>;
    if constexpr (I<Board::V) {
        auto &c=solver.c;
        U64 b=solver.board.template allowed<U64>(c,I);
        for (;b;b&=b-1) {
            int g=first(b);
            c[I]=c[g]; c[g]=I;
            U64 count=1;
            if constexpr (I+1<Board::V) count=solver.template search<I+1>();
            if (rank<count) {
                select_cycle<I+1>(solver,rank);
                return;
            }
            rank-=count;
            c[g]=c[I];
        }
        throw std::logic_error("rank outside subtree");
    }
}

double cpu_seconds() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)) std::abort();
    return ts.tv_sec+ts.tv_nsec*1e-9;
}

struct Sample {
    U64 index,weight,children,rank;
    Wide count;
    double cpu;
};

template<int N>
void pilot(int jobs,int threads,U64 seed) {
    constexpr int K=N-2;
    Square<K> inner;
    Square<N> outer;
    auto seeds=inner.seeds();
    std::mt19937_64 random(seed);
    std::vector<size_t> order(seeds.size());
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),random);
    jobs=std::min<int>(jobs,order.size());
    std::vector<Sample> samples(jobs);
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    auto begin=Clock::now();
    for (int t=0;t<threads;t++) workers.emplace_back([&] {
        Border<K> middle(inner);
        Border<N> border(outer);
        while (true) {
            int i=next.fetch_add(1);
            if (i>=jobs) break;
            auto &row=samples[i];
            row.index=order[i];
            auto &job=seeds[row.index];
            row.weight=job.weight;
            row.children=middle.solve(job.cycle);
            if (!row.children) continue;
            std::mt19937_64 rng(seed+1+row.index);
            row.rank=std::uniform_int_distribution<U64>(0,row.children-1)(rng);
            select_cycle<Square<K>::M>(middle,row.rank);
            typename Square<N>::Cycle input{};
            std::copy(middle.c.begin(),middle.c.end(),input.begin());
            double start=cpu_seconds();
            row.count=border.solve(input);
            row.cpu=cpu_seconds()-start;
        }
    });
    for (auto &w:workers) w.join();
    std::cout<<"center,weight,children,rank,completions,cpu_s\n";
    Wide check=0,total=0;
    double cpu=0;
    for (auto &s:samples) {
        std::cout<<s.index<<','<<s.weight<<','<<s.children<<','<<s.rank<<','
                 <<decimal(s.count)<<','<<s.cpu<<'\n';
        check+=Wide(s.weight)*s.children*K*K;
        total+=Wide(s.weight)*s.children*s.count*N*N;
        cpu+=s.cpu*s.children;
    }
    // An exact search would visit each representative once, irrespective
    // of weight. Estimating fold counts instead requires the orbit weight.
    double scale=double(seeds.size())/jobs;
    std::cerr<<"pilot n="<<N<<" centers="<<jobs<<" population="<<seeds.size()
             <<" seed="<<seed<<" elapsed_s="<<std::chrono::duration<double>(Clock::now()-begin).count()
             <<" estimated_inner="<<double(check)*scale
             <<" estimated_folds="<<double(total)*scale
             <<" estimated_border_cpu_hours="<<cpu*scale/3600<<"\n";
}
} // namespace

int main(int argc,char **argv) try {
    if (argc!=5) throw std::invalid_argument("usage: pilot N centers threads seed");
    int n=std::stoi(argv[1]),jobs=std::stoi(argv[2]),threads=std::stoi(argv[3]);
    U64 seed=std::stoull(argv[4]);
    if (jobs<1 || threads<1 || threads>256 || (n!=8 && n!=9))
        throw std::invalid_argument("expected N=8 or 9, positive centers and 1..256 threads");
    if (n==9) pilot<9>(jobs,threads,seed);
    else pilot<8>(jobs,threads,seed);
} catch(const std::exception &e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
