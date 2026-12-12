// Exact 7x7 count. The CPU merges equivalent prefixes and streams the
// weighted residual searches through a bounded CUDA pipeline.
#include "fold.hpp"
#include <cuda_runtime.h>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cstdlib>
using namespace folding;

namespace {
using Board=Square<7>;
using Cycle=Board::Cycle;
using Solver=Border<7>;
using Bits=unsigned long long;

#ifndef SPLIT
#define SPLIT 39
#endif
constexpr int split=SPLIT;
static_assert(split>=38 && split<=40);
constexpr int streams=3;
constexpr int block=64;
constexpr int capacity=1<<19;

void checked(cudaError_t error,const char *operation) {
    if (error!=cudaSuccess) {
        std::cerr<<operation<<" failed with "<<cudaGetErrorString(error)<<"\n";
        std::exit(1);
    }
}
#define GPU(op) checked((op),#op)

// A gap stores the successor and its four mates. Each mate uses six bits.
// An absent or not-yet-placed mate means the walk goes to the successor.
struct Task {
    Byte next[40];
    U64 weight;
};

struct Tables {
    unsigned cell[49];
    unsigned step[49];
};
__constant__ Tables table;

Tables make_tables(const Board &b) {
    Tables map{};
    for (int j=0;j<49;j++) {
        map.cell[j]=unsigned(j)<<24;
        for (int p=0;p<4;p++) map.cell[j]|=unsigned(b.mate[p][j])<<(6*p);
    }
    for (int j=split;j<49;j++) {
        int page=j==48?b.prev[25]:b.spoke[j];
        int src=j==48?25:b.anchor[j];
        // At an unanchored corner the second walk repeats the first.
        if (page<0) { page=b.prev[j]; src=j-1; }
        map.step[j]=(6*b.prev[j]) | ((6*page)<<8) | (src<<16);
    }
    return map;
}

__device__ __forceinline__ int step(unsigned word,int shift,int depth) {
    int mate=(word>>shift)&63;
    return mate<depth?mate:int(word>>24);
}

__global__ void finish(const Task *tasks,unsigned count,unsigned *cursor,Bits *total) {
    // Transposing by lane keeps the 32 accesses on distinct banks even
    // when every lane is following a different face.
    __shared__ unsigned links[48][block];
    __shared__ Bits undo[48-split][block];
    __shared__ unsigned cells[49],steps[49];
    int lane=threadIdx.x;
    if (lane<49) { cells[lane]=table.cell[lane]; steps[lane]=table.step[lane]; }
    __syncthreads();
    int depth=split-1;
    Bits weight=0,subtotal=0;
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
        Bits left=0,right=0;
        // Stop each walk independently, interleaving the two load chains.
        do {
            unsigned u=links[x][lane],v=links[y][lane];
            bool doneX=x==a && left,doneY=y==b && right;
            left|=1ULL<<x;
            right|=1ULL<<y;
            int nx=step(u,info&255,depth);
            int ny=step(v,(info>>8)&255,depth);
            x=doneX?a:nx;
            y=doneY?b:ny;
        } while (x!=a || y!=b);
        Bits choices=left&right;
        if (depth==48) {
            subtotal+=weight*__popcll(choices);
            choices=0;
        }
        while (!choices && depth>split) {
            --depth;
            Bits saved=undo[depth-split][lane];
            links[saved>>50][lane]=links[depth][lane];
            choices=saved&((1ULL<<49)-1);
        }
        if (choices) {
            int g=__ffsll(choices)-1;
            undo[depth-split][lane]=(Bits(g)<<50)|(choices&(choices-1));
            links[depth][lane]=links[g][lane];
            links[g][lane]=cells[depth];
            ++depth;
        } else --depth;
    }
    atomicAdd(total,subtotal);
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
    std::vector<Weighted> states[2];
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
    // At each cut the value field identifies a pending task, so a hit
    // adds multiplicity before any of the next layer is expanded.
    template<int Stop> void insert(std::vector<Weighted> &out,U64 weight) {
        Solver::Key key;
        int len;
        ++attempts;
        U64 h=cpu.project(Stop,key,len);
        if (!h) return;
        auto &e=cpu.levels[Stop].table[h>>(64-Solver::bits)];
        if (e.hash==h && (e.value>>32)==generation &&
            !std::memcmp(&e.key,&key,len)) {
            out[unsigned(e.value)].weight+=weight;
            ++hits;
            return;
        }
        e.hash=h;
        e.value=(generation<<32)|out.size();
        std::memcpy(&e.key,&key,len);
        out.push_back({cpu.c,weight});
    }
    template<int I,int Stop> void expand(U64 weight) {
        if constexpr (I==Stop) {
            if constexpr (I==split) emit(weight);
            else insert<Stop>(states[Stop==33?0:1],weight);
        } else {
            auto &c=cpu.c;
            auto &l=cpu.levels[I];
            U64 b=I==25?bit<U64>(25)-1:cpu.face(l,cpu.board.prev[I],I-1);
            if constexpr ((I-24)%6!=0) b&=cpu.face(l,cpu.board.spoke[I],cpu.board.anchor[I]);
            for (;b;b&=b-1) {
                int h=first(b);
                c[I]=c[h]; c[h]=I;
                expand<I+1,Stop>(weight);
                c[h]=c[I];
            }
        }
    }
    void produce(const Board::Job &job) {
        ++generation;
        for (auto &v:states) v.clear();
        cpu.choose_orientation(job.cycle);
        expand<25,33>(job.weight);
        for (const auto &s:states[0]) {
            cpu.c=s.cycle;
            expand<33,36>(s.weight);
        }
        for (const auto &s:states[1]) {
            cpu.c=s.cycle;
            expand<36,split>(s.weight);
        }
    }
};

double seconds(Clock::time_point then) {
    return std::chrono::duration<double>(Clock::now()-then).count();
}
} // namespace

int main(int argc,char **argv) try {
    auto start=Clock::now();
    int threads=argc>1?std::stoi(argv[1]):6;
    int limit=argc>2?std::stoi(argv[2]):0;
    int stride=argc>3?std::stoi(argv[3]):1;
    if (threads<1 || threads>32 || limit<0 || stride<=0 || argc>4)
        throw std::invalid_argument("usage: hybrid [CPU workers] [interior limit] [stride]");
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
    std::cerr<<props.name<<" blocks="<<blocks<<" split="<<split<<" threads="<<threads<<"\n";
    auto seeds=board.seeds();
    size_t jobs=(seeds.size()-1)/stride+1;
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
    GPU(cudaMalloc(&total,sizeof(Bits)));
    GPU(cudaMemset(total,0,sizeof(Bits)));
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
            p.produce(seeds[j*stride]);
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
    Bits sum;
    GPU(cudaMemcpy(&sum,total,sizeof(sum),cudaMemcpyDeviceToHost));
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
    std::cout<<sum*49<<"\n";
} catch (const std::exception &e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
