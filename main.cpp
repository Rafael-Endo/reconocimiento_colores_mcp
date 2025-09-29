#include <iostream>
#include <utility>
#include <functional>
#include <algorithm>
#include "vector"
#include "Perceptron.h"
#include "Neuralnet.h"
#include "MatrizPx.h"
#include "InputImg.h"
#include "JsonGF.h"
#include "HttpRequest.h"
#include <map>
#include <chrono>
#include <thread>
#include <opencv2/opencv.hpp>

using namespace std;

vector<vector<vector<vector<vector<int>>>>> datos(4);
const string INPUTIMG = "C:/proyectoPerceptron/InputImg/inputimg.jpg";
const string JSONPATH = "C:/proyectoPerceptron/jsongf/jsongf.json";
const string JSONPATHGRAFICAS = "C:/proyectoPerceptron/jsongf/graficas.json";
NeuralNet net;

void selColor(string& col1, string& col2, string& col3) {
	col1, col2, col3;
	cout << "Color 1 (Clase 1) : ";
	cin >> col1;
	cout << endl;
	cout << "Color 2 (Clase 2) : ";
	cin >> col2;
	cout << endl;
	cout << "Color 3 (Clase 3) : ";
	cin >> col3;
	cout << endl;
}

void uploadDatos() {
	for (int clase = 0; clase < 4; clase++) {
		MatrizPx imgClase(clase + 1);
		vector<vector<vector<vector<int>>>> tempMatrizPx = imgClase.getMatrizPx();
		if (tempMatrizPx.empty()) {
			cout << "Eror al cargar datos de clase -> " << clase + 1 << " main.ccp -> uploadDatos" << endl;
		}
		else {
			for (int i = 0; i < tempMatrizPx.size(); i++) {
				vector<vector<vector<int>>> tempImg = tempMatrizPx[i];
				datos[clase].push_back(tempImg);
			}

		}
	}
}

//int g = 0;
void mostrarDatos() {
	for (int clase = 0; clase < 4; clase++) {
		vector<vector<vector<vector<int>>>> temp = datos[clase];
		cout << "Imagenes clase -> " << clase + 1 << endl;
		for (int imagen = 0; imagen < temp.size(); imagen++) {
			vector<vector<vector<int>>> img = temp[imagen];
			cout << "[ ";
			for (int fila = 0; fila < img.size(); fila++) {
				for (int col = 0; col < img[fila].size(); col++) {
					cout << "(" << img[fila][col][0] << " , " << img[fila][col][1] << " , " << img[fila][col][2] << " , " << img[fila][col][3] << ") ";
					//g++;
				}
				cout << endl;
			}
			cout << " ]" << endl;
		}
	}

}

map<int, string> res;
map<string, int> resCl;
Perceptron C1, C2, C3, EX;

void initNN(const string& colorC1, const string& colorC2, const string& colorC3) {
	uploadDatos();

	res[1] = colorC1; res[2] = colorC2; res[3] = colorC3; res[4] = "null";
	resCl[colorC1] = 1; resCl[colorC2] = 2; resCl[colorC3] = 3; resCl["null"] = 4;

	net = NeuralNet(6, 0.05, 30, 1e-3);

	net.cargar_desde_matriz(datos);

	net.entrenar();

}

void showPre(const vector<pair<double, int>> cal) {
	for (auto& x : cal) {
		cout << "Color : " << res[x.second] << " | % = " << x.first << endl;
	}
}

string predecirInput(const vector<vector<int>>& input) {
	if (input.empty()) return "null";

	const int C = net.output_dim;
	const int NULL_IDX = C - 1;

	const double tau_px = 0.60;
	const double tau_img = 0.55;
	const double min_valid_ratio = 0.01;

	vector<double> sum_probs(C, 0.0);
	int total = 0, valid = 0;

	for (int px = 0; px < (int)input.size(); ++px) {
		if ((int)input[px].size() < 3) continue;
		int R = input[px][0], G = input[px][1], B = input[px][2];

		vector<double> p;
		(void)net.predecir_pixel(R, G, B, &p);
		total++;

		if (p[NULL_IDX] >= tau_px) continue;

		for (int i = 0; i < C; ++i) sum_probs[i] += p[i];
		valid++;
	}

	if (valid < max(1.0, min_valid_ratio * double(total))) {
		return "null";
	}

	for (int i = 0; i < C; ++i) sum_probs[i] /= double(valid);

	vector<double> mean3; mean3.reserve(C - 1);
	vector<int>    cls3;  cls3.reserve(C - 1);
	double s = 0.0;
	for (int i = 0; i < C; ++i) {
		if (i == NULL_IDX) continue;
		mean3.push_back(sum_probs[i]);
		cls3.push_back(i);
		s += sum_probs[i];
	}
	if (s > 0.0) for (double& v : mean3) v /= s;

	int best_k = 0;
	for (int k = 1; k < (int)mean3.size(); ++k)
		if (mean3[k] > mean3[best_k]) best_k = k;

	double conf = mean3[best_k];
	int best_cls_idx0 = cls3[best_k];
	int best_cls_1based = best_cls_idx0 + 1;

	if (conf < tau_img) return "null";

	return res[best_cls_1based];
}



const int ms = 250;
const string dirHttp = "http://10.237.128.227/capture/download";
const string dwnlImg = "C:/proyectoPerceptron/InputImg/inputimg.jpg";

int main()
{
	string color1, color2, color3;
	selColor(color1, color2, color3);
	initNN(color1, color2, color3);
	while (1) {
		bool request = HttpRequest::download(dirHttp, dwnlImg);
		if (!request) {
			cout << "Fallo en el Request" << endl;
			break;
		}
		InputImg in(INPUTIMG);
		vector<vector<int>> input = in.getMatrizInput();
		string res = predecirInput(input);
		int idx = resCl[res];
		if (idx == 4) {
			cout << "No esta pasando ningun color" << endl;
		}
		else {
			cout << "Color -> " << res << endl;
			JsonGF send(JSONPATH, idx);
		}
	}

	return 0;
}