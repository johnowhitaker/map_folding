#include "fold.hpp"

using namespace folding;
namespace {
struct Options {
    int threads=1;
    U64 start=0,limit=0,stride=1;
    bool check=false;
};

template<int N>
Wide reference(const Square<N> &board,typename Square<N>::Cycle &c,int i) {
    using Mask=std::conditional_t<(N<=8),U64,Wide>;
    if (i==N*N) return 1;
    Mask choices=board.template allowed<Mask>(c,i);
    if (i==N*N-1) return size_of_set(choices);
    Wide sum=0;
    for (;choices;choices&=choices-1) {
        int h=first(choices);
        if (h>=i) throw std::logic_error("invalid gap in reference search");
        c[i]=c[h]; c[h]=i;
        sum+=reference(board,c,i+1);
        c[h]=c[i];
    }
    return sum;
}

template<int N> Wide run(const Options &opt) {
    using Board=Square<N>;
    using Job=typename Board::Job;
    Board board;
    auto seeds=board.seeds();
    U64 index=0, selected=0;
    // Stream in bounded blocks. Keep high-variance interiors as separate
    // work items, with a dynamic queue for the last few workers.
    constexpr int block=32768;
    std::vector<Job> jobs;
    jobs.reserve(block);
    Wide answer=0;
    double solve_seconds=0;
    U64 lookups=0,hits=0,dead=0;
    std::vector<std::unique_ptr<Border<N>>> solvers;
    for (int t=0;t<opt.threads;t++) solvers.push_back(std::make_unique<Border<N>>(board));
    auto started=Clock::now();
    auto flush=[&](bool final) {
        if (jobs.empty()) return;
        auto begin=Clock::now();
        std::atomic<size_t> next{0};
        std::vector<std::thread> workers;
        std::vector<Wide> sums(opt.threads);
        for (int t=0;t<opt.threads;t++) workers.emplace_back([&,t] {
            auto &solver=*solvers[t];
            Wide sum=0;
            while (true) {
                auto j=next.fetch_add(1,std::memory_order_relaxed);
                if (j>=jobs.size()) break;
                auto &job=jobs[j];
                Wide count=solver.solve(job.cycle);
                if (opt.check && count!=reference(board,job.cycle,Board::M)) {
                    std::cerr<<"mismatch at interior "
                             <<opt.start+(selected-jobs.size()+j)*opt.stride<<"\n";
                    std::abort();
                }
                sum+=count*job.weight;
            }
            sums[t]=sum;
        });
        for (auto &w:workers) w.join();
        solve_seconds+=std::chrono::duration<double>(Clock::now()-begin).count();
        for (Wide x:sums) answer+=x*Board::V;
        jobs.clear();
        std::cerr<<"interiors="<<selected<<" subtotal="<<decimal(answer)<<" final="<<final
                 <<" elapsed_s="<<std::chrono::duration<double>(Clock::now()-started).count()<<"\n";
    };
    for (auto &seed:seeds) {
        auto visit=[&](const typename Board::Cycle &c) {
            U64 j=index++;
            if (j<opt.start || (j-opt.start)%opt.stride) return false;
            // Only publish a resumable boundary once the next job exists.
            if (jobs.size()==block) flush(false);
            jobs.push_back({c,seed.weight});
            ++selected;
            return opt.limit && selected>=opt.limit;
        };
        if (board.generate(seed.cycle,Board::seed_depth,Board::M,visit)) break;
    }
    flush(true);
    if (!selected) throw std::runtime_error("empty selection");
    for (auto &p:solvers) {
        lookups+=p->lookups; hits+=p->hits; dead+=p->dead;
    }
    std::cerr<<"visited_interiors="<<index<<" projections="<<lookups<<" hits="<<hits
             <<" infeasible="<<dead<<" solve_s="<<solve_seconds<<"\n";
    return answer;
}

U64 number(std::string_view s) {
    U64 x=0;
    auto [p,ec]=std::from_chars(s.data(),s.data()+s.size(),x);
    if (ec!=std::errc{} || p!=s.end()) throw std::invalid_argument("expected an unsigned integer");
    return x;
}
} // namespace

int main(int argc,char **argv) try {
    if (argc<2) throw std::invalid_argument(
        "usage: fold N [threads] [--start I] [--limit K] [--stride S] [--check]");
    auto n=number(argv[1]);
    if (n<1 || n>9) throw std::invalid_argument("N must be in 1..9");
    Options opt;
    opt.threads=std::max(1u,std::thread::hardware_concurrency());
    int i=2;
    if (i<argc && argv[i][0]!='-') {
        auto threads=number(argv[i++]);
        if (!threads || threads>256) throw std::invalid_argument("threads must be in 1..256");
        opt.threads=threads;
    }
    while (i<argc) {
        std::string_view a=argv[i++];
        if (a=="--check") { opt.check=true; continue; }
        if (i>=argc) throw std::invalid_argument("missing option value");
        auto v=number(argv[i++]);
        if (a=="--start") opt.start=v;
        else if (a=="--limit" && v) opt.limit=v;
        else if (a=="--stride" && v) opt.stride=v;
        else throw std::invalid_argument("invalid option or value");
    }
    bool slice=opt.start || opt.limit || opt.stride!=1;
    if (n<5 && slice) throw std::invalid_argument("slices require N >= 5");
    auto start=Clock::now();
    Wide total=0;
    switch(n) {
        case 1: total=1; break;
        case 2: total=8; break;
        case 3: { Square<3>::Cycle c{1,2}; total=18*reference(Square<3>(),c,3); break; }
        case 4: { Square<4>::Cycle c{1,2}; total=32*reference(Square<4>(),c,3); break; }
        case 5: total=run<5>(opt); break;
        case 6: total=run<6>(opt); break;
        case 7: total=run<7>(opt); break;
        case 8: total=run<8>(opt); break;
        case 9: total=run<9>(opt); break;
    }
    std::cerr<<(slice?"partial":"full")<<" n="<<n<<" threads="<<opt.threads
             <<" start="<<opt.start<<" limit="<<opt.limit<<" stride="<<opt.stride
             <<" total_s="<<std::chrono::duration<double>(Clock::now()-start).count()<<"\n";
    std::cout<<decimal(total)<<"\n";
} catch (const std::exception &ex) {
    std::cerr<<ex.what()<<"\n";
    return 1;
}
