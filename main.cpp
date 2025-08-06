#include <iostream>
#include <complex>
#include <thread>
#include <fstream>

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

void readWav(const char* filename, std::vector<float>& data, int& totalSamples, unsigned int& sampleRate, unsigned int& channels) {
    drwav_uint64 frameCount;

    // Read 16-bit signed PCM samples
    drwav_int16* raw = drwav_open_file_and_read_pcm_frames_s16(
        filename,
        &channels,
        &sampleRate,
        &frameCount,
        NULL);

    if (!raw) {
        std::cerr << "Failed to read WAV file: " << filename << std::endl;
        totalSamples = 0;
        return;
    }

    // Total number of samples = frames × channels
    totalSamples = static_cast<int>(frameCount * channels);
    data.resize(totalSamples);

    // Convert from int16 to float [-1.0, 1.0]
    for (int i = 0; i < totalSamples; ++i) {
        data[i] = raw[i] / 32768.0f;
    }

    // Clean up raw memory
    drwav_free(raw, NULL);

    // Optional: Debug info
    std::cout << "Loaded " << frameCount << " frames, "
              << channels << " channels, "
              << sampleRate << " Hz, "
              << totalSamples << " samples." << std::endl;
}

void writeWav(const char* filename, const std::vector<float>& data, const unsigned int channels, const unsigned int sampleRate) {
    drwav_data_format format;
    format.container = drwav_container_riff;
    format.format = DR_WAVE_FORMAT_IEEE_FLOAT;
    format.channels = channels;
    format.sampleRate = sampleRate;
    format.bitsPerSample = 32;

    drwav wav;
    if (!drwav_init_file_write(&wav, filename, &format, nullptr)) {
        std::cerr << "Failed to open WAV for writing\n";
    }

    // Write your float PCM samples:
    drwav_write_pcm_frames(&wav, data.size() / channels, data.data());
    drwav_uninit(&wav);

    std::cout << "Saved "
              << channels << " channels, "
              << sampleRate << " Hz, "
              << data.size() << " samples." << std::endl;
}

class ThreadPool {
    std::vector<std::thread> workers;
    std::vector<std::function<void()>> tasks;
    std::mutex queue_mutex;
    std::condition_variable cv;
    std::condition_variable finished_cv;
    bool stop = false;
    size_t active_tasks = 0;  // Tracks how many tasks are currently running
    std::atomic<size_t> total_enqueued{0};
    std::atomic<size_t> total_completed{0};

public:
    explicit ThreadPool(const size_t threads) {
        for (size_t i = 0; i < threads; ++i) {
            workers.emplace_back([this] {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(this->queue_mutex);
                        this->cv.wait(lock, [this] {
                            return this->stop || !this->tasks.empty();
                        });

                        if (this->stop && this->tasks.empty())
                            return;

                        task = std::move(this->tasks.back());
                        this->tasks.pop_back();
                        ++active_tasks;
                    }

                    task();

                    {
                        std::unique_lock<std::mutex> lock(this->queue_mutex);
                        --active_tasks;
                        ++total_completed;
                        if (tasks.empty() && active_tasks == 0) {
                            finished_cv.notify_all();
                        }
                    }
                }
            });
        }
    }

    ~ThreadPool() {
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto &worker : workers)
            worker.join();
    }

    void enqueue(std::function<void()> task) {
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            tasks.push_back(std::move(task));
            ++total_enqueued;
        }
        cv.notify_one();
    }

    // Wait for all tasks to finish
    void wait_for_tasks() {
        std::unique_lock<std::mutex> lock(queue_mutex);
        finished_cv.wait(lock, [this] {
            return tasks.empty() && active_tasks == 0;
        });
    }

    size_t tasks_left() {
        std::unique_lock<std::mutex> lock(queue_mutex);
        return total_enqueued - total_completed;
    }

};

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

std::complex<double> testFrequency(const std::vector<std::complex<double>>& P, const int freq) {
    std::complex<double> sum;
    const int samples = int(P.size());
    double baseAngle = 2 * M_PI * freq / samples;

    std::complex<double> p;
    double real, imag, c, s;
    for (int i = 0; i < samples; i++) {
        p = P[i];
        real = p.real();
        imag = p.imag();
        if (real != 0) {
            c = cos(i * baseAngle);
            sum += std::complex<double>(real*c, 0);
        }
        if (imag != 0) {
            s = sin(i * baseAngle);
            sum += std::complex<double>(0, imag*s);
        }
    }
    return sum;
}

std::vector<std::complex<double>> DFT(const std::vector<std::complex<double>>& P) {
    std::vector<std::thread> threads;
    int numThreads = int(std::thread::hardware_concurrency());
    ThreadPool pool(numThreads);

    int samples = int(P.size());
    int stepSize = 100;

    std::vector<std::complex<double>> out(samples);
    for (int testFreq = 0; testFreq <= samples/2; testFreq+=stepSize) {
        int min = testFreq;
        int max = testFreq + stepSize;
        if (max > samples/2) max = samples/2;

        pool.enqueue([&out, min, max, P]() {
            for (int i = min; i < max; i++) {
                out[i] = testFrequency(P, i);
            }
        }
        );
    }

    while (pool.tasks_left() > 0) {
        std::cout << "\r" << pool.tasks_left() << std::flush;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    return out;
}

double createSample(const std::vector<std::vector<float>> &sig, double t) {
    double v = 0;
    for (auto & j : sig) {
        double cosV = j[1]*cos(j[0]*2*M_PI*t);
        double sinV = j[3]*sin(j[2]*2*M_PI*t);
        v += cosV+sinV;
    }
    return v;
}

std::vector<double> signal(const std::vector<std::vector<float>>& sig, int samples, float time) {
    std::vector<double> out(samples);
    int numThreads = int(std::thread::hardware_concurrency());
    ThreadPool pool(numThreads);
    int stepSize = 100;

    for (int i = 0; i < samples; i+=stepSize) {
        int min = i;
        int max = i + stepSize;
        if (max >= samples) max = samples-1;

        pool.enqueue([&out, min, max, sig, time, samples]() {
            for (int j = min; j < max; j++) {
                const double t = double(j)/double(samples)*time;
                out[j] = createSample(sig, t);
            }
        }
        );
    }

    while (pool.tasks_left() > 0) {
        std::cout << "\r" << pool.tasks_left() << std::flush;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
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
            if (sameLine <= 4) {
                for (int i = 0; i <= sameLine; i++) std::cout << prevLine << std::endl;
            } else {
                std::cout << "-" << sameLine+1 << "-  " << prevLine << std::endl;
            }
            prevLine = line;
            sameLine = 0;
        }
        ptr ++;
    }
    if (sameLine <= 4) {
        for (int i = 0; i <= sameLine; i++) std::cout << prevLine << std::endl;
    } else {
        std::cout << "-" << sameLine+1 << "-  " << prevLine << std::endl;
    }
}

void extractSignal(const char* inFilename, const char* outFilename) {
    std::vector<float> sigF;
    int samples;
    unsigned int sampleRate, channels;
    readWav(inFilename, sigF, samples, sampleRate, channels);
    float time = float(samples)/float(sampleRate)/float(channels);
    samples /= int(channels);
    std::cout << "Time: " << time << std::endl;

    std::vector<double> sigD;
    sigD.reserve(sigF.size());
    for (int i = 0; i < sigF.size(); i+=int(channels)) sigD.push_back(sigF[i]);

    std::vector<std::complex<double>> a = realToComplex(sigD, false);
    std::cout << a.size() << std::endl;
    std::cout << std::endl;

    std::chrono::time_point<std::chrono::system_clock> start = std::chrono::system_clock::now();
    std::vector<std::complex<double>> aF = DFT(a);
    std::chrono::time_point<std::chrono::system_clock> end = std::chrono::system_clock::now();
    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << diff.count() << std::endl;


    std::ofstream output(outFilename);
    std::string print;
    double eps = 1e-6;
    auto scaler = std::complex<double>(1/float(samples));
    for (int i = 0; i < samples/2+1; i++) {
        bool isDouble = i != 0 and i != samples/2;
        std::complex<double> c = aF[i]*scaler*std::complex<double>(int(isDouble)+1);

        if (std::abs(c.real()) < eps) c.real(0);
        if (std::abs(c.imag()) < eps) c.imag(0);

        if (c.real() > 0 or c.imag() < 0) {
            output << "(" << std::to_string(float(i)/time) + ", " << std::to_string(c.real()) << ")" << std::endl;
        }
    }
    output.close();
}

void loadSignal(const char* inFilename, const char* outFilename, int samples, int sampleRate) {
    std::ifstream input(inFilename);
    float time = float(samples)/float(sampleRate);
    std::vector<std::vector<float>> sig;
    std::string line;
    while (std::getline(input, line)) {
        line = line.substr(1, line.size()-2);

        float freq, amp;

        std::stringstream ss(line);
        char comma;
        ss >> freq >> comma >> amp;

        sig.push_back({freq, amp, 0, 0});
    }
    input.close();

    std::vector<double> sigD = signal(sig, samples, time);
    std::vector<float> sigF;
    sigF.reserve(sigD.size());
    for (double i : sigD) sigF.emplace_back(i);

    writeWav(outFilename, sigF, 1, sampleRate);
}

int main() {
    extractSignal("birdChirp.wav", "signal.txt");
    loadSignal("signal.txt", "birdChirpRecreated.wav", 155648, 44100);
}