// Exact 7x7 count or timing of sampled 8x8 and 9x9 jobs.
// The CPU merges equivalent prefixes and streams the weighted residual
// searches through a bounded CUDA pipeline.
#include "fold.hpp"
#include <cuda_runtime.h>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cstdlib>
#include <fstream>
using namespace folding;

namespace {
#ifndef SIDE
#define SIDE 7
#endif
constexpr int n=SIDE;
static_assert(n>=7 && n<=9);
using Board=Square<n>;
constexpr int V=Board::V,M=Board::M;
// Choose a single projection. On even sides an earlier one saves CPU
// time at the cost of sending more partial cycles to the GPU.
constexpr int cut=V-(n==8 ? 2*n+2 : 2*n-1);
static_assert(Border<n>::cache_at(V-cut));
constexpr int width=n==9?7:6;
using Cycle=Board::Cycle;
using Solver=Border<n>;
using Bits=unsigned long long;

#ifndef SPLIT
#define SPLIT (V-n-(n==9 ? 2 : 3))
#endif
constexpr int split=SPLIT;
static_assert(split>cut && split<V-n);
constexpr int streams=4;
#ifndef BLOCK
#define BLOCK 64
#endif
constexpr int block=BLOCK;
static_assert(block>=32 && block%32==0);
constexpr int capacity=1<<19;
using Mask=std::conditional_t<n==9,Wide,Bits>;

void checked(cudaError_t error,const char *operation) {
    if (error!=cudaSuccess) {
        std::cerr<<operation<<" failed with "<<cudaGetErrorString(error)<<"\n";
        std::exit(1);
    }
}
#define GPU(op) checked((op),#op)

// Each task sends just the placed part of the successor permutation.
// The kernel translates it to four packed mate fields per gap. The
// absent mate of a grid boundary cell is encoded as that cell itself.
struct __align__(16) Task {
    Byte next[split];
    U64 weight;
};

struct Tables {
    unsigned cell[V];
    unsigned step[V];
};
__constant__ Tables table;

Tables make_tables(const Board &b) {
    Tables map{};
    for (int j=0;j<V;j++) {
        if constexpr (n<9) map.cell[j]=unsigned(j)<<24;
        for (int p=0;p<4;p++) {
            int k=b.mate[p][j];
            map.cell[j]|=unsigned(k==V ? j : k)<<(width*p);
        }
    }
    for (int j=split;j<V;j++) {
        int page=j==V-1?b.prev[M]:b.spoke[j];
        int src=j==V-1?M:b.anchor[j];
        // At an unanchored corner the second walk repeats the first.
        if (page<0) { page=b.prev[j]; src=j-1; }
        map.step[j]=(width*b.prev[j]) | ((width*page)<<8) | (src<<16);
    }
    return map;
}

__device__ __forceinline__ int step(unsigned word,int shift,int depth,const unsigned *cells) {
    int mate=(word>>shift)&((1<<width)-1);
    if (mate<depth) return mate;
    // With 7-bit labels the successor no longer fits next to its four
    // mates. Recover it by following the same matching backwards.
    if constexpr (n==9) return (cells[mate]>>shift)&127;
    else return int(word>>24);
}

__device__ __forceinline__ int gap_index(Mask mask) {
    if constexpr (n==9) {
        if (!Bits(mask)) return 64+__ffsll(Bits(Wide(mask)>>64))-1;
    }
    return __ffsll(Bits(mask))-1;
}
__device__ __forceinline__ int count_gaps(Mask mask) {
    int count=__popcll(Bits(mask));
    if constexpr (n==9) count+=__popcll(Wide(mask)>>64);
    return count;
}

__global__ void finish(const Task *tasks,unsigned count,unsigned *cursor,Bits *total) {
    // Transposing by lane keeps the 32 accesses on distinct banks even
    // when every lane is following a different face.
    __shared__ unsigned links[V-1][block];
    __shared__ Mask undo[V-1-split][block];
    __shared__ unsigned cells[V],steps[V];
    int lane=threadIdx.x;
    for (int h=lane;h<V;h+=block) { cells[h]=table.cell[h]; steps[h]=table.step[h]; }
    __syncthreads();
    int depth=split-1;
    Bits weight=0;
    Mask subtotal=0;
    for (;;) {
        if (depth<split) {
            unsigned job=atomicAdd(cursor,1);
            if (job>=count) break;
            Task task=tasks[job];
            weight=task.weight;
            #pragma unroll
            for (int j=0;j<split;j++) links[j][lane]=cells[task.next[j]];
            depth=split;
        }
        unsigned info=steps[depth];
        int a=depth-1,b=info>>16;
        int x=a,y=b;
        Mask left=0,right=0;
        // Stop each walk independently, interleaving the two load chains.
        bool pass=false;
        do {
            unsigned u=links[x][lane],v=links[y][lane];
            left|=Mask(1)<<x;
            right|=Mask(1)<<y;
            int nx=step(u,info&255,depth,cells);
            int ny=step(v,(info>>8)&255,depth,cells);
            x=(x==a && pass)?a:nx;
            y=(y==b && pass)?b:ny;
            pass=true;
        } while (x!=a || y!=b);
        Mask choices=left&right;
        if (depth==V-1) {
            subtotal+=Mask(weight)*count_gaps(choices);
            choices=0;
        }
        while (!choices && depth>split) {
            --depth;
            // The selected gap is always the lowest set bit. Saving
            // the whole mask also works when all 64 bits are needed.
            Mask saved=undo[depth-split][lane];
            links[gap_index(saved)][lane]=links[depth][lane];
            choices=saved&(saved-1);
        }
        if (choices) {
            int g=gap_index(choices);
            undo[depth-split][lane]=choices;
            links[depth][lane]=links[g][lane];
            links[g][lane]=cells[depth];
            ++depth;
        } else --depth;
    }
    Bits old=atomicAdd(total,Bits(subtotal));
    if constexpr (n==9)
        atomicAdd(total+1,Bits(Wide(subtotal)>>64)+(old+Bits(subtotal)<old));
}

struct Batch { Task *data; unsigned used; };
struct Queue {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Batch*> free,ready;
    bool done=false;
    void give(std::deque<Batch*> &queue,Batch *b) {
        std::lock_guard lock(mutex);
        queue.push_back(b);
        changed.notify_all();
    }
    Batch *get(std::deque<Batch*> &queue) {
        std::unique_lock lock(mutex);
        changed.wait(lock,[&]{ return !queue.empty() || done; });
        if (queue.empty()) return nullptr;
        Batch *b=queue.front();
        queue.pop_front();
        return b;
    }
    void close() {
        std::lock_guard lock(mutex);
        done=true; changed.notify_all();
    }
};

struct Weighted { Cycle cycle; U64 weight; };
struct Producer {
    Solver cpu;
    Queue &pipe;
    Batch *batch=nullptr;
    std::vector<Weighted> states;
    U64 generation=0,attempts=0,hits=0;
    Producer(const Board &b,Queue &q):cpu(b),pipe(q){}
    void send() {
        if (batch) pipe.give(pipe.ready,batch);
        batch=nullptr;
    }
    void emit(U64 weight) {
        if (!batch) {
            batch=pipe.get(pipe.free);
            batch->used=0;
        }
        auto &t=batch->data[batch->used++];
        std::memcpy(t.next,cpu.c.data(),split);
        t.weight=weight;
        if (batch->used==capacity) send();
    }
    // The value field identifies a pending task, so a hit adds
    // multiplicity before any of the next layer is expanded.
    void insert(U64 weight) {
        Solver::Key key;
        int len;
        ++attempts;
        U64 h=cpu.project(cut,key,len);
        if (!h) return;
        auto &e=cpu.levels[cut].table[h>>(64-Solver::bits)];
        if (e.hash==h && (e.value>>32)==generation &&
            !std::memcmp(&e.key,&key,len)) {
            states[unsigned(e.value)].weight+=weight;
            ++hits;
            return;
        }
        if (states.size()>=bit<U64>(32)) throw std::overflow_error("too many pending states");
        e.hash=h;
        e.value=(generation<<32)|states.size();
        std::memcpy(&e.key,&key,len);
        states.push_back({cpu.c,weight});
    }
    template<int I> void expand(U64 weight) {
        if constexpr (I==split) emit(weight);
        else if constexpr (I==cut) insert(weight);
        else advance<I>(weight);
    }
    template<int I> void advance(U64 weight) {
        auto &c=cpu.c;
        auto &l=cpu.levels[I];
        auto b=I==M?Solver::one(M)-1:cpu.face(l,cpu.board.prev[I],I-1);
        if constexpr ((I-M+1)%(n-1)!=0) b&=cpu.face(l,cpu.board.spoke[I],cpu.board.anchor[I]);
        for (;b;b&=b-1) {
            int h=first(b);
            c[I]=c[h]; c[h]=I;
            expand<I+1>(weight);
            c[h]=c[I];
        }
    }
    void produce(const Board::Job &job) {
        ++generation;
        states.clear();
        cpu.choose_orientation(job.cycle);
        expand<M>(job.weight);
        for (const auto &s:states) {
            cpu.c=s.cycle;
            advance<cut>(s.weight);
        }
    }
};

double seconds(Clock::time_point then) {
    return std::chrono::duration<double>(Clock::now()-then).count();
}
// Sample files come from sample.cpp. Check that each record is a cycle
// and that its full interior can be built by legal insertions.
std::vector<Board::Job> read_sample(const Board &board,const char *path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open sample");
    std::vector<Board::Job> jobs;
    std::string line;
    while (std::getline(file,line)) {
        Board::Job job{};
        auto [p,ec]=std::from_chars(line.data(),line.data()+line.size(),job.weight);
        if (ec!=std::errc{} || job.weight<1 || job.weight>16 ||
            line.data()+line.size()-p!=2*M+1 || *p++!=' ')
            throw std::runtime_error("bad sample record");
        Cycle before{};
        for (int i=0;i<M;i++,p+=2) {
            unsigned h=0;
            auto r=std::from_chars(p,p+2,h,16);
            if (r.ec!=std::errc{} || r.ptr!=p+2 || h>=M)
                throw std::runtime_error("bad successor");
            job.cycle[i]=h;
            before[h]=i;
        }
        Cycle c=job.cycle;
        for (int i=M-1;i>0;--i) {
            int h=before[i];
            if (h>=i || c[h]!=i) throw std::runtime_error("invalid cycle");
            c[h]=c[i];
            before[c[h]]=h;
            if (!(board.allowed<U64>(c,i)&bit<U64>(h))) throw std::runtime_error("invalid folding");
        }
        jobs.push_back(job);
    }
    if (file.bad() || jobs.empty()) throw std::runtime_error("empty or unreadable sample");
    return jobs;
}
} // namespace

int main(int argc,char **argv) try {
    auto start=Clock::now();
    int threads=argc>1?std::stoi(argv[1]):6;
    int limit=0,stride=1,offset=0;
    if constexpr (n==7) {
        if (argc>2) limit=std::stoi(argv[2]);
        if (argc>3) stride=std::stoi(argv[3]);
        if (argc>4) offset=std::stoi(argv[4]);
        if (limit<0 || stride<=0 || offset<0 || argc>5)
            throw std::invalid_argument("usage: hybrid [workers] [limit] [stride] [offset]");
    } else if (argc!=3) throw std::invalid_argument("usage: hybridN workers sample-file");
    if (threads<1 || threads>64) throw std::invalid_argument("expected 1..64 CPU workers");
    Board board;
    Tables map=make_tables(board);
    GPU(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    GPU(cudaMemcpyToSymbol(table,&map,sizeof(map)));
    cudaDeviceProp props;
    GPU(cudaGetDeviceProperties(&props,0));
    int per=0;
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,finish,block,0));
    if (!per) throw std::runtime_error("no active CUDA blocks");
    int blocks=props.multiProcessorCount*per;
    std::cerr<<props.name<<" n="<<n<<" blocks="<<blocks<<" split="<<split<<" threads="<<threads<<"\n";
    auto seeds=n==7?board.seeds(threads):read_sample(board,argv[2]);
    if (size_t(offset)>=seeds.size()) throw std::invalid_argument("offset exceeds job count");
    size_t jobs=(seeds.size()-offset-1)/stride+1;
    if (limit && size_t(limit)<jobs) jobs=limit;
    Queue pipe;
    std::vector<Batch> buffers(threads+streams+1);
    for (auto &b:buffers) {
        GPU(cudaMallocHost(&b.data,sizeof(Task)*capacity));
        pipe.free.push_back(&b);
    }
    struct Flight {
        cudaStream_t stream;
        Task *device;
        unsigned *cursor;
        Batch *batch=nullptr;
    };
    Flight flights[streams];
    for (auto &f:flights) {
        GPU(cudaStreamCreateWithFlags(&f.stream,cudaStreamNonBlocking));
        GPU(cudaMalloc(&f.device,sizeof(Task)*capacity));
        GPU(cudaMalloc(&f.cursor,sizeof(unsigned)));
    }
    Bits *total;
    GPU(cudaMalloc(&total,2*sizeof(Bits)));
    GPU(cudaMemset(total,0,2*sizeof(Bits)));
    GPU(cudaDeviceSynchronize());
    std::atomic<size_t> next{0};
    std::vector<std::thread> producers;
    auto initialized=Clock::now();
    std::atomic<U64> attempts=0,hits=0;
    for (int t=0;t<threads;t++) producers.emplace_back([&]{
        Producer p(board,pipe);
        for (;;) {
            size_t j=next.fetch_add(1);
            if (j>=jobs) break;
            p.produce(seeds[offset+j*stride]);
        }
        p.send();
        attempts+=p.attempts;
        hits+=p.hits;
    });
    std::thread closer([&] {
        for (auto &t:producers) t.join();
        pipe.close();
    });
    // The GPU can work on a new batch while the preceding kernel is
    // draining a few unusually large subtrees. Reuse pinned buffers only
    // after the corresponding transfer and kernel have both finished.
    U64 tasks=0;
    int current=0;
    while (auto b=pipe.get(pipe.ready)) {
        auto &f=flights[current];
        if (f.batch) {
            GPU(cudaStreamSynchronize(f.stream));
            pipe.give(pipe.free,f.batch);
        }
        f.batch=b;
        GPU(cudaMemcpyAsync(f.device,b->data,sizeof(Task)*b->used,cudaMemcpyHostToDevice,f.stream));
        GPU(cudaMemsetAsync(f.cursor,0,sizeof(unsigned),f.stream));
        finish<<<blocks,block,0,f.stream>>>(f.device,b->used,f.cursor,total);
        GPU(cudaGetLastError());
        tasks+=b->used;
        current=(current+1)%streams;
    }
    GPU(cudaDeviceSynchronize());
    closer.join();
    Bits result[2];
    GPU(cudaMemcpy(result,total,sizeof(result),cudaMemcpyDeviceToHost));
    Wide sum=(Wide(result[1])<<64)|result[0];
    for (auto &b:buffers) GPU(cudaFreeHost(b.data));
    for (auto &f:flights) {
        GPU(cudaStreamDestroy(f.stream));
        GPU(cudaFree(f.device));
        GPU(cudaFree(f.cursor));
    }
    GPU(cudaFree(total));
    std::cerr<<"jobs="<<jobs<<" projections="<<attempts<<" hits="<<hits<<" tasks="<<tasks
             <<" pipeline_s="<<seconds(initialized)
             <<" total_s="<<seconds(start)<<"\n";
    std::cout<<decimal(sum*V)<<"\n";
} catch (const std::exception &e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
