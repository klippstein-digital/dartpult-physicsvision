// PhysicsVision – Bildgenerator mit exakt bekannter Wahrheit (Forschungscode, kein Produktcode).
// Weltkoordinaten in mm: Ursprung = Bull, x nach rechts, y nach oben, z zum Werfer. Faserfläche liegt bei z = 0,
// der Drahtkäfig als schmales Band bei z = wire_h. Kamera: Lochkamera mit radialer Restverzeichnung k1.
// Übersetzen: siehe renderer.py
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define MAXD 4
typedef struct {
    double C[3], a[3], e1[3], e2[3];
    double sp, Lb, Ls, Lf, rp, rb, rs, W;
    double cp[3], cb[3], cs[3], cf[3];
    double gper, gamp, rh, dark;
    double cf2[3], sper, tap, ks, mark;
} Dart;

typedef struct {
    double f, cx, cy, k1;
    double R[9], O[3];
    double L[3], Lrad, amb, dif;
    double dr[6], dth[20];
    double wire_w, wire_h;
    double col[4][3], wcol[3], ncol[3], wall[3];
    double tex, hole, fade;
    int64_t seed, nd;
    double L2[3], L2rad, dif2, lcol[3], acol[3];
    double spur, ring_w, num_st, num_sl, num_r, num_ring, sur_r, sur[3], alpha;
    double logo[6][4], logoc[6][3];
    Dart d[MAXD];
} Scene;

static const double RING[6] = {6.35, 15.9, 99.0, 107.0, 162.0, 170.0};
static const int ORDER[20] = {20,1,18,4,13,6,10,15,2,17,3,19,7,16,8,11,14,9,12,5};

typedef struct { double t; int type; int di; double s; double n[3]; double w; } Hit; // type: 0 nichts, 1 Spitze, 2 Barrel, 3 Shaft/Flight

static inline double dot(const double *a, const double *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

static inline uint32_t mix(uint32_t h) { h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16; return h; }
static inline double hash2(int x, int y, uint32_t s) {
    return mix((uint32_t)x * 374761393U + (uint32_t)y * 668265263U + s * 2246822519U) / 4294967296.0;
}
static double vnoise(double x, double y, uint32_t s) {
    int ix = (int)floor(x), iy = (int)floor(y);
    double fx = x - ix, fy = y - iy;
    fx = fx*fx*(3 - 2*fx); fy = fy*fy*(3 - 2*fy);
    double a = hash2(ix, iy, s), b = hash2(ix+1, iy, s), c = hash2(ix, iy+1, s), d = hash2(ix+1, iy+1, s);
    return (a*(1-fx) + b*fx)*(1-fy) + (c*(1-fx) + d*fx)*fy;
}

// Kegelstumpf um die Pfeilachse, Radius r0 + k*(s - s0) für s in [s0, s1]
static inline int cone(const double *p, const double *D, const double *a, double s0, double s1, double r0, double r1, double tmax, double *tout, double *sout, double *n) {
    double k = (r1 - r0) / (s1 - s0);
    double pa = dot(p, a), da = dot(D, a);
    double qx = p[0] - pa*a[0], qy = p[1] - pa*a[1], qz = p[2] - pa*a[2];
    double ex = D[0] - da*a[0], ey = D[1] - da*a[1], ez = D[2] - da*a[2];
    double c0 = r0 + k*(pa - s0), c1 = k*da;
    double A = ex*ex + ey*ey + ez*ez - c1*c1;
    double B = qx*ex + qy*ey + qz*ez - c0*c1;
    double Cq = qx*qx + qy*qy + qz*qz - c0*c0;
    double disc = B*B - A*Cq;
    if (disc <= 0 || fabs(A) < 1e-14) return 0;
    double sq = sqrt(disc);
    double t0 = (-B - sq) / A, t1 = (-B + sq) / A;
    if (t0 > t1) { double x = t0; t0 = t1; t1 = x; }
    for (int i = 0; i < 2; i++) {
        double t = i ? t1 : t0;
        if (t <= 1e-6 || t >= tmax) continue;
        double s = pa + t*da;
        if (s < s0 || s > s1) continue;
        double r = r0 + k*(s - s0);
        if (r <= 0) continue;
        n[0] = (qx + t*ex)/r; n[1] = (qy + t*ey)/r; n[2] = (qz + t*ez)/r;
        *tout = t; *sout = s;
        return 1;
    }
    return 0;
}

static inline double wing(const Dart *d, double s, double s0) {
    double u = s - s0;
    if (u < 0 || u > d->Lf) return -1;
    double w = d->W * (u < 12 ? u/12 : 1.0);
    if (u > d->Lf - 6) w *= 1.0 - 0.25*(u - d->Lf + 6)/6;
    return w;
}

static void trace_darts(const Scene *sc, const double *O, const double *D, double tmax, Hit *h, double pass) {
    h->type = 0; h->t = tmax;
    double DD = dot(D, D);
    for (int i = 0; i < sc->nd; i++) {
        const Dart *d = &sc->d[i];
        double p[3] = {O[0]-d->C[0], O[1]-d->C[1], O[2]-d->C[2]};
        double Ltot = d->sp + d->Lb + d->Ls + d->Lf;
        // Hüllprüfung: kleinster Abstand Strahl – Achsgerade
        double nx = D[1]*d->a[2]-D[2]*d->a[1], ny = D[2]*d->a[0]-D[0]*d->a[2], nz = D[0]*d->a[1]-D[1]*d->a[0];
        double nn = nx*nx + ny*ny + nz*nz;
        if (nn > 1e-9*DD) {
            double dist = fabs(p[0]*nx + p[1]*ny + p[2]*nz) / sqrt(nn);
            if (dist > d->W + 1) continue;
        }
        double t, s, n[3];
        double b0 = d->sp, b1 = d->sp + d->Lb, f0 = b1 + d->Ls;
        #define TRY(S0,S1,R0,R1,TY) if (cone(p, D, d->a, S0, S1, R0, R1, h->t, &t, &s, n)) { h->t = t; h->type = TY; h->di = i; h->s = s; h->n[0]=n[0]; h->n[1]=n[1]; h->n[2]=n[2]; }
        TRY(0, b0, d->rp, d->rp, 1)
        TRY(b0, b0+d->tap, d->rp+0.5, d->rb, 2)
        TRY(b0+d->tap, b1-4, d->rb, d->rb, 2)
        TRY(b1-4, b1, d->rb, d->rs+0.6, 2)
        TRY(b1, f0+0.9*d->Lf, d->rs, d->rs, 3)
        #undef TRY
        if (pass > sc->alpha) continue;
        for (int w = 0; w < 2; w++) {
            const double *e = w ? d->e2 : d->e1, *m = w ? d->e1 : d->e2; // m = Normale der Flügelebene
            double den = dot(D, m);
            if (fabs(den) < 1e-9) continue;
            double tt = -dot(p, m) / den;
            if (tt <= 1e-6 || tt >= h->t) continue;
            double q[3] = {p[0]+tt*D[0], p[1]+tt*D[1], p[2]+tt*D[2]};
            double ss = dot(q, d->a), ww = fabs(dot(q, e));
            if (ss < f0 || ss > Ltot) continue;
            if (ww <= wing(d, ss, f0)) {
                h->t = tt; h->type = 3; h->di = i; h->s = ss; h->w = dot(q, e);
                double sg = den > 0 ? -1 : 1;
                h->n[0] = sg*m[0]; h->n[1] = sg*m[1]; h->n[2] = sg*m[2];
            }
        }
    }
}

static int blocked(const Scene *sc, const double *P, const double *L, double pass) {
    double D[3] = {L[0]-P[0], L[1]-P[1], L[2]-P[2]};
    Hit h;
    trace_darts(sc, P, D, 1.0, &h, pass);
    return h.type != 0;
}

// Winkel 0 = oben, im Uhrzeigersinn
static inline double cw(double x, double y) { double a = atan2(x, y); return a < 0 ? a + 2*M_PI : a; }

static int is_wire(const Scene *sc, double x, double y) {
    double r = sqrt(x*x + y*y), hw = sc->wire_w * 0.5;
    if (r > 172 + sc->spur) return 0;
    for (int j = 0; j < 6; j++) if (fabs(r - RING[j] - sc->dr[j]) < 0.5*sc->ring_w) return 1;
    if (r > RING[1] + sc->dr[1] && r < RING[5] + sc->dr[5] + sc->spur) {
        double a = cw(x, y), st = M_PI/10;
        int i = (int)floor(a/st) % 20; // Grenze i liegt bei (i+0.5)*18 Grad
        double da = a - (i + 0.5)*st - sc->dth[i];
        if (fabs(r*da) < hw) return 1;
    }
    return 0;
}

// Feldindex: ring 0 Bull,1 Outer,2 innen einfach,3 Triple,4 aussen einfach,5 Doppel,6 daneben; sektor 0..19
EXPORT void field_at(const Scene *sc, double x, double y, int *ring, int *sec) {
    double r = sqrt(x*x + y*y);
    int k = 0;
    while (k < 6 && r > RING[k] + sc->dr[k]) k++;
    *ring = k;
    double a = cw(x, y), st = M_PI/10;
    int i = (int)floor(a/st) % 20;
    double da = a - (i + 0.5)*st - sc->dth[i];
    *sec = da > 0 ? (i + 1) % 20 : i;
}

static const uint8_t SEG7[10] = {0x3f,0x06,0x5b,0x4f,0x66,0x6d,0x7d,0x07,0x7f,0x6f};
static int digit_ink(int dg, double x, double y, double st, double sl) {
    x -= sl*y; // Ziffer 11 breit, 20 hoch, Ursprung Mitte
    uint8_t m = SEG7[dg];
    double hw = 4.2, hh = 8.7;
    #define H(yy) (fabs(y-(yy))<st && fabs(x)<hw+st)
    #define V(xx,yy) (fabs(x-(xx))<st && fabs(y-(yy))<hh/2+st*0.5)
    if ((m&1) && H(hh)) return 1;
    if ((m&2) && V(hw,hh/2)) return 1;
    if ((m&4) && V(hw,-hh/2)) return 1;
    if ((m&8) && H(-hh)) return 1;
    if ((m&16) && V(-hw,-hh/2)) return 1;
    if ((m&32) && V(-hw,hh/2)) return 1;
    if ((m&64) && H(0)) return 1;
    return 0;
}

static void board_color(const Scene *sc, double x, double y, double *c) {
    double r = sqrt(x*x + y*y);
    uint32_t sd = (uint32_t)sc->seed;
    if (r > 225.5) {
        double v = 0.85 + 0.3*vnoise(x/40, y/40, sd+9);
        for (int k = 0; k < 3; k++) c[k] = (r < sc->sur_r ? sc->sur[k] : sc->wall[k])*v;
        return;
    }
    int ring, sec;
    field_at(sc, x, y, &ring, &sec);
    const double *b;
    if (ring == 6) {
        b = sc->col[0];
        for (int k = 0; k < 3; k++) c[k] = b[k]*0.8;
        double st = M_PI/10, a = cw(x, y);
        int i = (int)floor(a/st + 0.5) % 20;
        double an = i*st, lx = x*cos(an) - y*sin(an), ly = x*sin(an) + y*cos(an) - sc->num_r;
        if (i > 5 && i < 15) { lx = -lx; ly = -ly; }
        int v = ORDER[i], ink;
        if (v >= 10) ink = digit_ink(v/10, lx + 7.2, ly, sc->num_st, sc->num_sl) || digit_ink(v%10, lx - 7.2, ly, sc->num_st, sc->num_sl);
        else ink = digit_ink(v, lx, ly, sc->num_st, sc->num_sl);
        if (sc->num_ring > 0 && fabs(r - sc->num_r - 11.5) < sc->num_ring) ink = 1;
        // Erfundene Aufdrucke: Farbflecken in Schriftgroesse, keine Marken
        for (int q = 0; q < 6; q++) {
            const double *g = sc->logo[q]; if (g[1] <= 0) continue;
            double da = a - g[0]; if (da > M_PI) da -= 2*M_PI; if (da < -M_PI) da += 2*M_PI;
            double u = da*r, rr = r - g[2];
            if (fabs(u) > g[1] || fabs(rr) > g[3]) continue;
            int solid = q >= 4, txt = vnoise(u*0.42 + 31*q, rr*0.30 + 7*q, sd+21) > 0.47 && fmod(fabs(u) + 100, 6.5) > 1.1;
            if (solid ? !(txt && fabs(rr) < 0.6*g[3]) : txt) for (int k = 0; k < 3; k++) c[k] = sc->logoc[q][k];
        }
        if (ink) for (int k = 0; k < 3; k++) c[k] = sc->ncol[k];
    } else {
        int odd = sec & 1; // gerade: schwarz/rot, ungerade: creme/gruen
        if (ring == 0) b = sc->col[2];
        else if (ring == 1) b = sc->col[3];
        else if (ring == 3 || ring == 5) b = odd ? sc->col[3] : sc->col[2];
        else b = odd ? sc->col[1] : sc->col[0];
        for (int k = 0; k < 3; k++) c[k] = b[k];
    }
    double g = 1 + sc->tex*2*(vnoise(x*1.7, y*1.7, sd+1) - 0.5) + sc->tex*1.2*(vnoise(x/6, y/6, sd+2) - 0.5);
    if (sc->fade > 0) {
        double fd = sc->fade*vnoise(x/18, y/18, sd+5);
        double m = (c[0]+c[1]+c[2])/3;
        for (int k = 0; k < 3; k++) c[k] = c[k]*(1-fd) + fd*(0.6*m + 0.10);
    }
    int gx = (int)floor(x/3), gy = (int)floor(y/3);
    double hot = -1; // Einstichdichte, nur bei Bedarf berechnet
    for (int ix = gx-1; ix <= gx+1; ix++) for (int iy = gy-1; iy <= gy+1; iy++) {
        double hh = hash2(ix, iy, sd+3);
        if (hh >= sc->hole*1.85) continue;
        if (hot < 0) hot = exp(-((x*x) + (y-103)*(y-103))/(2*28*28.0)) + 0.6*exp(-(x*x + y*y)/(2*22*22.0)) + 0.25;
        if (hh < sc->hole*hot) {
            double hx = (ix + hash2(ix, iy, sd+4))*3, hy = (iy + hash2(ix, iy, sd+6))*3;
            double rr = 0.45 + 0.55*hash2(ix, iy, sd+7);
            if ((x-hx)*(x-hx) + (y-hy)*(y-hy) < rr*rr) g *= 0.42;
        }
    }
    for (int i = 0; i < sc->nd; i++) {
        double dx = x - sc->d[i].C[0], dy = y - sc->d[i].C[1], q = sqrt(dx*dx + dy*dy)/sc->d[i].rh;
        if (q < 1.6) g *= 1 - sc->d[i].dark*exp(-q*q*1.6);
    }
    for (int k = 0; k < 3; k++) c[k] *= g;
}

static inline void pixel_ray(const Scene *sc, double u, double v, double *D) {
    double xd = (u - sc->cx)/sc->f, yd = (v - sc->cy)/sc->f, x = xd, y = yd;
    for (int i = 0; i < 3; i++) { double r2 = x*x + y*y, g = 1 + sc->k1*r2; x = xd/g; y = yd/g; }
    const double *R = sc->R;
    D[0] = R[0]*x + R[3]*y + R[6];
    D[1] = R[1]*x + R[4]*y + R[7];
    D[2] = R[2]*x + R[5]*y + R[8];
}

static int first_hit(const Scene *sc, const double *D, Hit *h, double *P, int *wire, double pass) {
    double tb = D[2] < -1e-9 ? -sc->O[2]/D[2] : 1e12;
    trace_darts(sc, sc->O, D, tb, h, pass);
    *wire = 0;
    if (h->type) return h->type;
    double th = (sc->wire_h - sc->O[2])/D[2];
    double X = sc->O[0] + th*D[0], Y = sc->O[1] + th*D[1];
    if (is_wire(sc, X, Y)) { *wire = 1; P[0] = X; P[1] = Y; P[2] = sc->wire_h; return 0; }
    P[0] = sc->O[0] + tb*D[0]; P[1] = sc->O[1] + tb*D[1]; P[2] = 0;
    return 0;
}

static void shade(const Scene *sc, const double *D, const double *Lj, const double *Lk, const double *rn, double *c) {
    Hit h; double P[3]; int wire;
    const double *LL[2] = {Lj, Lk}; double df[2] = {sc->dif, sc->dif2};
    if (first_hit(sc, D, &h, P, &wire, rn[0])) {
        const Dart *d = &sc->d[h.di];
        double Q[3] = {sc->O[0]+h.t*D[0], sc->O[1]+h.t*D[1], sc->O[2]+h.t*D[2]}, dn = sqrt(dot(D,D));
        const double *b = h.type == 1 ? d->cp : h.type == 2 ? d->cb : d->cs;
        double m = 1, sh0 = d->sp + d->Lb;
        if (h.type == 3 && h.s > sh0 + d->Ls) b = (d->sper > 0 && fmod(h.s + 0.8*fabs(h.w) + 100, d->sper) < 0.5*d->sper) ? d->cf2 : d->cf;
        else if (h.type == 3 && d->mark > 0 && h.s > sh0 + 5 && h.s < sh0 + 0.6*d->Ls && vnoise(h.s*0.9, h.n[1]*2, (uint32_t)sc->seed+31) > 1 - d->mark) b = d->cf2;
        if (h.type == 2) {
            double u = h.s - d->sp;
            if (u > d->tap + 2 && u < d->Lb - 6) { double q = fmod(u, d->gper)/d->gper; m = 1 - d->gamp*(q < 0.4) + 0.8*d->gamp*(q > 0.88); }
        }
        double ks = h.type == 3 ? 0.08 : d->ks;
        for (int k = 0; k < 3; k++) c[k] = m*b[k]*sc->amb*sc->acol[k];
        for (int z = 0; z < 2; z++) {
            const double *L = LL[z]; double l[3] = {L[0]-Q[0], L[1]-Q[1], L[2]-Q[2]}, ln = sqrt(dot(l,l));
            double nl = dot(h.n, l)/ln; if (h.type == 3) nl = fabs(nl); if (nl < 0) nl = 0;
            double hv[3] = {l[0]/ln - D[0]/dn, l[1]/ln - D[1]/dn, l[2]/ln - D[2]/dn}, hn = sqrt(dot(hv,hv))+1e-9;
            double sp = dot(h.n, hv)/hn; sp = sp > 0 ? pow(sp, 24) : 0;
            for (int k = 0; k < 3; k++) c[k] += (m*b[k]*nl + ks*sp)*df[z]*sc->lcol[k];
        }
        return;
    }
    double b[3];
    if (wire) { double v = 0.7 + 0.6*vnoise(P[0]*0.8, P[1]*0.8, (uint32_t)sc->seed+11); for (int k = 0; k < 3; k++) b[k] = sc->wcol[k]*v; }
    else board_color(sc, P[0], P[1], b);
    for (int k = 0; k < 3; k++) c[k] = b[k]*sc->amb*sc->acol[k];
    for (int z = 0; z < 2; z++) {
        const double *L = LL[z]; double l[3] = {L[0]-P[0], L[1]-P[1], L[2]-P[2]}, nl = l[2]/sqrt(dot(l,l)), lit = 1;
        if (sc->nd && blocked(sc, P, L, rn[1+z])) lit = 0;
        if (lit > 0 && !wire) { double q = sc->wire_h/l[2]; if (is_wire(sc, P[0]+q*l[0], P[1]+q*l[1])) lit = 0.3; }
        for (int k = 0; k < 3; k++) c[k] += b[k]*df[z]*nl*lit*sc->lcol[k];
    }
}

EXPORT void render(const Scene *sc, int x0, int y0, int w, int h, int n, float *rgb) {
    uint32_t sd = (uint32_t)sc->seed + 77;
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double acc[3] = {0,0,0};
        for (int s = 0; s < n*n; s++) {
            double ju = (s%n + hash2(i*7+s, j, sd))/n, jv = (s/n + hash2(i, j*7+s, sd+1))/n;
            double D[3], c[3], Lj[3], Lk[3], rn[3] = {hash2(i*3+s, j+s*7, sd+5), hash2(i+s*3, j*5+s, sd+6), hash2(i*11+s, j+s, sd+7)};
            pixel_ray(sc, x0 + i + ju - 0.5, y0 + j + jv - 0.5, D);
            double a = 2*M_PI*hash2(i+s*13, j+s*31, sd+2), q = sc->Lrad*sqrt(hash2(i+s*17, j+s*5, sd+3));
            Lj[0] = sc->L[0] + q*cos(a); Lj[1] = sc->L[1] + q*sin(a); Lj[2] = sc->L[2];
            a = 2*M_PI*hash2(i+s*19, j+s*23, sd+8); q = sc->L2rad*sqrt(hash2(i+s*29, j+s*3, sd+9));
            Lk[0] = sc->L2[0] + q*cos(a); Lk[1] = sc->L2[1] + q*sin(a); Lk[2] = sc->L2[2];
            shade(sc, D, Lj, Lk, rn, c);
            for (int k = 0; k < 3; k++) acc[k] += c[k];
        }
        for (int k = 0; k < 3; k++) rgb[3*(j*w+i)+k] = (float)(acc[k]/(n*n));
    }
}

// Klassen: 0 Brett, 1 Spitze, 2 Barrel, 3 Shaft/Flight, 4 Pfeilschatten auf dem Brett. inst = Dartnummer+1
EXPORT void labels(const Scene *sc, double x0, double y0, double sx, double sy, int w, int h, uint8_t *cls, uint8_t *inst) {
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) {
        double D[3], P[3]; Hit ht; int wire;
        pixel_ray(sc, x0 + i*sx, y0 + j*sy, D);
        int ty = first_hit(sc, D, &ht, P, &wire, 0);
        if (ty) { cls[j*w+i] = ty; inst[j*w+i] = ht.di + 1; }
        else { cls[j*w+i] = (sc->nd && !wire && blocked(sc, P, sc->L, 0)) ? 4 : 0; inst[j*w+i] = 0; }
    }
}

// Sichtbarkeit der Stahlspitze an Achspositionen s: 1 = erster Treffer ist die Spitze dieses Darts
EXPORT void visible(const Scene *sc, int k, const double *s, int n, uint8_t *out) {
    const Dart *d = &sc->d[k];
    for (int i = 0; i < n; i++) {
        double D[3], P[3]; Hit h; int wire;
        for (int q = 0; q < 3; q++) D[q] = d->C[q] + s[i]*d->a[q] - sc->O[q];
        out[i] = first_hit(sc, D, &h, P, &wire, 0) == 1 && h.di == k;
    }
}

EXPORT void project(const Scene *sc, const double *P, int n, double *uv) {
    const double *R = sc->R;
    for (int i = 0; i < n; i++) {
        double p[3] = {P[3*i]-sc->O[0], P[3*i+1]-sc->O[1], P[3*i+2]-sc->O[2]};
        double X = dot(R, p), Y = dot(R+3, p), Z = dot(R+6, p), x = X/Z, y = Y/Z, g = 1 + sc->k1*(x*x + y*y);
        uv[2*i] = sc->cx + sc->f*x*g; uv[2*i+1] = sc->cy + sc->f*y*g;
    }
}
