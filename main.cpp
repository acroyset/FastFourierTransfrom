#include <iostream>
#include <complex>

std::vector<std::complex<double>> FFT(const std::vector<std::complex<double>>& P) {
  int n = int(P.size());
  if (n == 1) return P;

  std::vector<std::complex<double>> w;
  for (int i = 0; i < n; i++) {
    float a = float(i)*float(M_PI*2.0)/float(n);
    w.emplace_back(cos(a), sin(a));
  }
  std::vector<std::complex<double>> Pe, Po;
  for (int i = 0; i < n/2; i++) {
    Pe.push_back(P[i*2]);
  }
  for (int i = 0; i < n/2; i++) {
    Po.push_back(P[i*2+1]);
  }
  std::vector<std::complex<double> > Ye = FFT(Pe);
  std::vector<std::complex<double> > Yo = FFT(Po);

  std::vector<std::complex<double>> y(n, 0);
  for (int i = 0; i < n/2; i++) {
    y[i] = Ye[i] + w[i]*Yo[i];
    y[i+int(floor(n/2))] = Ye[i] - w[i]*Yo[i];
  }
  return y;
}

std::vector<std::complex<double>> IFFT(const std::vector<std::complex<double>>& P, const bool end = true) {
  int n = int(P.size());
  if (n == 1) return P;

  std::vector<std::complex<double>> w;
  for (int i = 0; i < n; i++) {
    float a = -float(i)*float(M_PI*2.0)/float(n);
    w.emplace_back(cos(a), sin(a));
  }
  std::vector<std::complex<double>> Pe, Po;
  for (int i = 0; i < n/2; i++) {
    Pe.push_back(P[i*2]);
  }
  for (int i = 0; i < n/2; i++) {
    Po.push_back(P[i*2+1]);
  }
  std::vector<std::complex<double> > Ye = IFFT(Pe, false);
  std::vector<std::complex<double> > Yo = IFFT(Po, false);

  std::vector<std::complex<double>> y(n, 0);
  for (int i = 0; i < n/2; i++) {
    y[i] = Ye[i] + w[i]*Yo[i];
    y[i+int(floor(n/2))] = Ye[i] - w[i]*Yo[i];
  }
  if (end) {
    for (std::complex<double>& i : y) {
      i /= float(n);
    }
  }
  return y;
}

std::vector<std::complex<double>> DFT(const std::vector<std::complex<double>>& P) {
    int samples = int(P.size());
    std::vector<std::complex<double>> out(samples);
    for (int testFreq = 0; testFreq < int(samples)/2+1; testFreq++) {
        std::complex<double> sum;

        for (int i = 0; i < samples; i++) {
            std::complex<double> p = P[i];
            std::complex wave(cos(i*2*M_PI*testFreq/samples), sin(i*2*M_PI*testFreq/samples));
            sum += p*wave;
        }
        out[testFreq] = sum;
    }
    return out;
}

std::vector<double> signal(std::vector<std::vector<float>> sig, int samples, float time) {
    std::vector<double> out;
    for (int i = 0; i < samples; i++) {
        double t = double(i)/double(samples)*time;
        double v = 0;
        for (int j = 0; j < sig.size(); j++) {
            double cosV = sig[j][0]*cos(j*2*M_PI*t);
            double sinV = sig[j][1]*sin(j*2*M_PI*t);
            v += cosV+sinV;
        }
        out.push_back(v);
    }
    return out;
}

unsigned int nextPowerOfTwo(unsigned int x) {
    if (x == 0) return 1;

    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    x++;
    return x;
}

void addPadding (std::vector<std::complex<double>>& vec) {
    int n = int(vec.size());
    if ((n > 0 && (n & (n - 1)) == 0)) return;
    int nextP2 = int(nextPowerOfTwo(n));
    for (int i = n; i < nextP2; i++) {
        vec.emplace_back(0,0);
    }

}

std::vector<std::complex<double>> realToComplex(const std::vector<double>& in, bool padding = true) {
    std::vector<std::complex<double>> out;
    out.reserve(in.size());
    for (double i : in) {
        out.emplace_back(i);
    }
    if (padding) addPadding(out);
    return out;
}

void printL(const std::string& str) {
    int ptr = 0;
    int n = int(str.size());
    std::string prevLine;
    std::string line;
    int sameLine = 0;
    while (ptr < n) {
        line.clear();
        while (ptr < n && str[ptr] != '\n') line += str[ptr++];
        if (line == prevLine) {
            sameLine ++;
        } else {
            if (sameLine == 0) {
                std::cout << prevLine << std::endl;
            } else {
                std::cout << "-" << sameLine+1 << "-  " << prevLine << std::endl;
            }
            prevLine = line;
            sameLine = 0;
        }
        ptr ++;
    }
    if (sameLine == 0) {
        std::cout << prevLine << std::endl;
    } else {
        std::cout << "-" << sameLine+1 << "-  " << prevLine << std::endl;
    }
}

int main() {
    int samples = 65536;
    std::vector<std::vector<float>> sigA = {{3,0}, {1,9},{0, 0}, {6, 2}, {4,0}, {0, 2}, {4, 4}};
    std::vector<double> sig = signal(sigA, samples, 1);
    std::vector<std::complex<double>> a = realToComplex(sig, false);
    std::cout << a.size() << std::endl;
    std::cout << std::endl;

    std::chrono::time_point<std::chrono::system_clock> start = std::chrono::system_clock::now();
    std::vector<std::complex<double>> aF = FFT(a);
    std::chrono::time_point<std::chrono::system_clock> end = std::chrono::system_clock::now();
    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << diff.count() << std::endl;


    std::string print;
    double eps = 1e-6;
    auto scaler = std::complex<double>(1/float(samples));
    for (int i = 0; i < samples/2+1; i++) {
        bool isDouble = i != 0 and i != samples/2;
        std::complex<double> c = aF[i]*scaler*std::complex<double>(int(isDouble)+1);
        //c = aF[i];

        if (std::abs(c.real()) < eps) c.real(0);
        if (std::abs(c.imag()) < eps) c.imag(0);

        print += "(" + std::to_string(c.real()) + "," + std::to_string(c.imag()) + ")\n";
    }
    printL(print);
}