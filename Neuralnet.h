#pragma once
#ifndef NEURALNET_H
#define NEURALNET_H

#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iostream>

using std::vector;
using std::mt19937;
using std::normal_distribution;
using std::cout;
using std::endl;

struct Sample {
    vector<double> x;
    int y;
    Sample() {}
    Sample(double R, double G, double B, int y_) {
        x = { R / 255.0, G / 255.0, B / 255.0 };
        y = y_;
    }
};

struct NeuralNet {
    int input_dim;
    int hidden_dim;
    int output_dim;
    double lr;
    int max_epochs;
    double tol;

    vector<Sample> data;

    vector<vector<double>> W1;
    vector<double>         b1;
    vector<vector<double>> W2;
    vector<double>         b2;

    NeuralNet() : input_dim(3), hidden_dim(6), output_dim(3),
        lr(0.05), max_epochs(50), tol(1e-3) {
    }

    NeuralNet(int H, double lr_, int epochs, double tol_ = 1e-3)
        : input_dim(3), hidden_dim(H), output_dim(0),
        lr(lr_), max_epochs(epochs), tol(tol_) {
    }

    static double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }
    static double dsigmoid_from_a(double a) { return a * (1.0 - a); }
    static int argmax(const vector<double>& v) {
        return int(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
    }
    static vector<double> softmax(const vector<double>& z) {
        double m = *std::max_element(z.begin(), z.end());
        double sum = 0.0;
        vector<double> e(z.size());
        for (size_t i = 0; i < z.size(); ++i) { e[i] = std::exp(z[i] - m); sum += e[i]; }
        for (size_t i = 0; i < z.size(); ++i) { e[i] /= sum; }
        return e;
    }
    static double cross_entropy(const vector<double>& p, int y) {
        const double eps = 1e-12;
        return -std::log(std::max(p[y], eps));
    }

    void init_params(int C) {
        output_dim = C;
        W1.assign(hidden_dim, vector<double>(input_dim, 0.0));
        b1.assign(hidden_dim, 0.0);
        W2.assign(output_dim, vector<double>(hidden_dim, 0.0));
        b2.assign(output_dim, 0.0);

        mt19937 rng(42);
        normal_distribution<double> N(0.0, 0.01);

        for (int h = 0; h < hidden_dim; ++h) {
            for (int i = 0; i < input_dim; ++i) W1[h][i] = N(rng);
            b1[h] = N(rng);
        }
        for (int c = 0; c < output_dim; ++c) {
            for (int h = 0; h < hidden_dim; ++h) W2[c][h] = N(rng);
            b2[c] = N(rng);
        }
    }

    void cargar_desde_matriz(const vector<vector<vector<vector<vector<int>>>>>& datos) {
        data.clear();
        int Cmax = -1;
        for (int clase = 0; clase < (int)datos.size(); ++clase) {
            for (int img = 0; img < (int)datos[clase].size(); ++img) {
                const auto& M = datos[clase][img];
                for (int fila = 0; fila < (int)M.size(); ++fila) {
                    for (int col = 0; col < (int)M[fila].size(); ++col) {
                        int R = M[fila][col][0];
                        int G = M[fila][col][1];
                        int B = M[fila][col][2];
                        int y = M[fila][col][3];
                        if (y <= 0) continue;
                        y -= 1;
                        data.emplace_back(double(R), double(G), double(B), y);
                        if (y > Cmax) Cmax = y;
                    }
                }
            }
        }
        if (data.empty()) {
            cout << "Dataset vacío en NeuralNet::cargar_desde_matriz " << endl;
        }
        init_params(Cmax + 1);
        cout << "Cargados " << data.size() << " pixeles, C=" << output_dim << endl;
    }

    struct Cache {
        vector<double> x;
        vector<double> z1;
        vector<double> a1;
        vector<double> z2;
        vector<double> p;
        int y; 
    };

    Cache forward_una(const Sample& s) const {
        Cache c;
        c.x = s.x;
        c.y = s.y;

        c.z1.assign(hidden_dim, 0.0);
        for (int h = 0; h < hidden_dim; ++h) {
            double sum = b1[h];
            for (int i = 0; i < input_dim; ++i) sum += W1[h][i] * c.x[i];
            c.z1[h] = sum;
        }

        c.a1.resize(hidden_dim);
        for (int h = 0; h < hidden_dim; ++h) c.a1[h] = sigmoid(c.z1[h]);

        c.z2.assign(output_dim, 0.0);
        for (int cidx = 0; cidx < output_dim; ++cidx) {
            double sum = b2[cidx];
            for (int h = 0; h < hidden_dim; ++h) sum += W2[cidx][h] * c.a1[h];
            c.z2[cidx] = sum;
        }

        c.p = softmax(c.z2);
        return c;
    }


    double backprop_sgd(const Cache& c) {
        vector<double> delta2 = c.p;
        delta2[c.y] -= 1.0;
        vector<vector<double>> dW2(output_dim, vector<double>(hidden_dim, 0.0));
        vector<double> db2(output_dim, 0.0);
        for (int cidx = 0; cidx < output_dim; ++cidx) {
            db2[cidx] = delta2[cidx];
            for (int h = 0; h < hidden_dim; ++h) {
                dW2[cidx][h] = delta2[cidx] * c.a1[h];
            }
        }
        vector<double> delta1(hidden_dim, 0.0);
        for (int h = 0; h < hidden_dim; ++h) {
            double m = 0.0;
            for (int cidx = 0; cidx < output_dim; ++cidx) {
                m += W2[cidx][h] * delta2[cidx];
            }
            delta1[h] = m * dsigmoid_from_a(c.a1[h]);
        }

        vector<vector<double>> dW1(hidden_dim, vector<double>(input_dim, 0.0));
        vector<double> db1_(hidden_dim, 0.0);
        for (int h = 0; h < hidden_dim; ++h) {
            db1_[h] = delta1[h];
            for (int i = 0; i < input_dim; ++i) {
                dW1[h][i] = delta1[h] * c.x[i];
            }
        }

        for (int cidx = 0; cidx < output_dim; ++cidx) {
            b2[cidx] -= lr * db2[cidx];
            for (int h = 0; h < hidden_dim; ++h) {
                W2[cidx][h] -= lr * dW2[cidx][h];
            }
        }
        for (int h = 0; h < hidden_dim; ++h) {
            b1[h] -= lr * db1_[h];
            for (int i = 0; i < input_dim; ++i) {
                W1[h][i] -= lr * dW1[h][i];
            }
        }

        return cross_entropy(c.p, c.y);
    }

    void entrenar() {
        if (data.empty()) {
            cout << "No hay datos: llama a cargar_desde_matriz() antes de entrenar.\n";
            return;
        }
        mt19937 rng(123);

        for (int epoch = 0; epoch < max_epochs; ++epoch) {
            std::shuffle(data.begin(), data.end(), rng);

            double loss_sum = 0.0;
            int aciertos = 0;

            for (const auto& s : data) {
                Cache c = forward_una(s);
                int pred = argmax(c.p);
                if (pred == s.y) aciertos++;
                loss_sum += backprop_sgd(c);
            }

            double loss_avg = loss_sum / double(data.size());
            double acc = 100.0 * double(aciertos) / double(data.size());
            cout << "Epoch " << epoch
                << " | loss=" << loss_avg
                << " | acc=" << acc << "%\n";

            if (loss_avg < tol) {
                cout << "Paro temprano: pérdida promedio < tol\n";
                break;
            }
        }
    }


    int predecir_pixel(int R, int G, int B, vector<double>* probs_out = nullptr) const {
        Sample s(double(R), double(G), double(B), 0);
        Cache c = forward_una(s);
        if (probs_out) *probs_out = c.p;
        return argmax(c.p);
    }
};

#endif 
