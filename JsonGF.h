#pragma once
#ifndef JSONGF_H
#define JSONGF_H

#include <vector>
#include <fstream>
#include <random>
#include <limits>
#include <iostream>
#include <string>
#include <tuple>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>

using namespace std;

using json = nlohmann::json;

struct JsonGF {

	JsonGF(
		const string &path,
		const vector<vector<double>> &c1WT,
		const vector<vector<double>> &c2WT,
		const vector<vector<double>> &c3WT,
		const vector<double> &c1ET,
		const vector<double>& c2ET,
		const vector<double>& c3ET
		) {
		ifstream input_file(path);
		json GF;
		input_file >> GF;
		GF["clase1WT"] = c1WT; GF["clase2WT"] = c2WT; GF["clase3WT"] = c3WT;
		GF["clase1ET"] = c1ET; GF["clase2ET"] = c2ET; GF["clase3ET"] = c3ET;
		ofstream out_file(path, ios::trunc);
		out_file << GF.dump(4);
	}
	JsonGF(
		const string &path,
		const int& idxClase
	) {
		ifstream input_file(path);
		json gf;
		input_file >> gf;
		gf["opcion"] = idxClase;
		ofstream out_file(path, ios::trunc);
		out_file << gf.dump(4);
	}

	JsonGF(
		const string &path, 
		const vector<vector<vector<vector<vector<int>>>>> &datos,
		const vector<double> &W1,
		const vector<double> &W2,
		const vector<double> &W3,
		const string &color1,
		const string &color2,
		const string &color3
	) {
		vector<vector<double>> normDatos;
		const double norm = 255.0;
		for (int clase = 0; clase < 3; clase++) {
			for (int imagen = 0; imagen < datos[clase].size(); imagen++) {
				vector<vector<vector<int>>> img = datos[clase][imagen];
				for (int fila = 0; fila < img.size(); fila++) {
					for (int col = 0; col < img[fila].size(); col++) {
						double R = img[fila][col][0] * 1.0;
						double G = img[fila][col][1] * 1.0;
						double B = img[fila][col][2] * 1.0;
						R /= norm; G /= norm; B /= norm;
						normDatos.push_back({ R, G, B});
;					}
				}
			}

		}
		ifstream input_file(path);
		json graficas;
		input_file >> graficas;
		graficas["datos"] = normDatos;
		graficas["clase1Pesos"] = W1; graficas["clase2Pesos"] = W2;  graficas["clase3Pesos"] = W3;
		graficas["clase1Color"] = color1; graficas["clase2Color"] = color2; graficas["clase3Color"] = color3;
		ofstream out_file(path, ios::trunc);
		out_file << graficas.dump(4);
	}
};







#endif