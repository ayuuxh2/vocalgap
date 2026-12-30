// Standalone WebAssembly front end and network. No filesystem, allocator or network.
#define FRAMES 2048
#define N 512
#define HOP 320
#define B 48
#define D 49
#define W 32
#define COUNT (5*D*W + W + 5*(3*W*W + W) + W + 1)
#define TAU 6.283185307179586
#define EXPORTED __attribute__((visibility("default")))

extern double cos(double);
extern double sin(double);
extern double pow(double, double);
extern double log10(double);
extern double exp(double);
static float audio[FRAMES*HOP+N], params[COUNT], scores[FRAMES], levels[FRAMES];
static float input[FRAMES*D], left[FRAMES*W], right[FRAMES*W];
static float window[N], wr[N/2], wi[N/2], mel[B][N/2+1];
static int rev[N], first[B], last[B];

EXPORTED float *samples(void) { return audio; }
EXPORTED float *weights(void) { return params; }
EXPORTED float *predictions(void) { return scores; }
EXPORTED float *peaks(void) { return levels; }
EXPORTED int weight_count(void) { return COUNT; }
EXPORTED int capacity(void) { return FRAMES; }

static float clip(float v) { return v < -1 ? -1 : (v > 1 ? 1 : v); }

EXPORTED void init(void) {
    for (int n=0; n<N; ++n) {
        window[n] = (float)(.5 - .5*cos(TAU*n/N));
        int r=0;
        for (int j=0; j<9; ++j) r = (r << 1) | ((n >> j)&1);
        rev[n] = r;
        if (n < N/2) {
            wr[n] = (float)cos(TAU*n/N);
            wi[n] = (float)-sin(TAU*n/N);
        }
    }
    double pts[B+2];
    for (int i=0; i<B+2; ++i) pts[i]=755.*pow(8450./755.,(double)i/(B+1))-700.;
    for (int b=0; b<B; ++b) {
        first[b] = N/2;
        for (int k=0; k<=N/2; ++k) {
            double f = k*16000./N;
            double l=(f-pts[b])/(pts[b+1]-pts[b]);
            double r=(pts[b+2]-f)/(pts[b+2]-pts[b+1]);
            if (l<=0 || r<=0) continue;
            mel[b][k] = (float)(l<r?l:r);
            if (k<first[b]) first[b] = k;
            last[b] = k;
        }
    }
}

static void features(int t) {
    float re[N], im[N], power[N/2+1], peak=0;
    for (int i=0; i<N; ++i) {
        float x=audio[t*HOP+i], a=(x<0 ? -x : x);
        if (a>peak) peak=a;
        re[rev[i]] = x*window[i];
        im[i] = 0;
    }
    levels[t] = peak;
    for (int length=2; length<=N; length*=2) {
        const int half=length/2;
        for (int i=0; i<N; i+=length) {
            for (int j=0; j<half; ++j) {
                int a=i+j, b=a+half, k=j*(N/length);
                float r=wr[k]*re[b]-wi[k]*im[b], q=wi[k]*re[b]+wr[k]*im[b];
                re[b]=re[a]-r; im[b]=im[a]-q;
                re[a]+=r; im[a]+=q;
            }
        }
    }
    for(int i=0;i<=N/2;++i) power[i]=re[i]*re[i]+im[i]*im[i];
    float top=-1.e6f, *f=input+t*D;
    for(int b=0;b<B;++b) {
        float p=0;
        for(int k=first[b]; k<=last[b]; ++k) p+=mel[b][k]*power[k];
        f[b]=(float)(10.*log10(p/16384.+1.e-10));
        if(f[b]>top) top=f[b];
    }
    for(int b=0;b<B;++b) f[b]=clip((f[b]-top+25)/25);
    f[B]=clip((top+40)/35);
}

static int layer(int frames, float *src, float *dst, int in, int radius, int step, int off, int skip) {
    float *w=params+off, *bias=w+(2*radius+1)*in*W;
    for(int t=0;t<frames;++t) {
        float *out=dst+t*W;
        for(int j=0;j<W;++j) out[j]=bias[j];
        for(int k=-radius;k<=radius;++k) {
            int f=t+k*step;
            if(f<0 || f>=frames) continue;
            float *v=src+f*in;
            float *kw=w+(k+radius)*in*W;
            for(int i=0;i<in;++i) {
                float value=v[i];
                for(int j=0;j<W;++j) out[j]+=value*kw[i*W+j];
            }
        }
        for(int j=0;j<W;++j) {
            float s=out[j]+(skip ? src[t*W+j] : 0);
            out[j]=s>0?s:0;
        }
    }
    return off+(2*radius+1)*in*W+W;
}

EXPORTED int infer(int count) {
    if (count<=0 || count>FRAMES) return 0;
    for(int t=0;t<count;++t) features(t);
    int off=layer(count,input,left,D,2,1,0,0);
    float *src=left, *dst=right;
    for(int d=1; d<=16; d*=2) {
        off=layer(count,src,dst,W,1,d,off,1);
        float *tmp=src; src=dst; dst=tmp;
    }
    for(int t=0;t<count;++t) {
        float sum=params[off+W];
        for(int i=0;i<W;++i) sum+=src[t*W+i]*params[off+i];
        scores[t]=levels[t]<1.e-5f ? 0 : (float)(1./(1.+exp(-sum)));
    }
    return count;
}
