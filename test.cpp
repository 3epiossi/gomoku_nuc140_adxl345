#include <stdio.h>
#include <string.h>
#include <string>
#include <iostream>
#include <iomanip>
#include <thread>
#include <chrono>
#include "SerialPort.h"
#include "mingw.thread.h"
using namespace std;
char inputData[INPUT_DATA_BYTES];
double inputValDbl = 0.0;
double oldFreq = 60.0;

char comport[] = "COM3";
char* port = comport;

int main(){
    SerialPort nuc140(port);

    if(nuc140.isConnected()){
        cout << "Connected to " << port << '\n';
    }
    else{
        cin.get();
    }

    while(nuc140.isConnected()){
        nuc140.ReadSerialPort(inputData, INPUT_DATA_BYTES);
        string inputValStr(inputData);

        cout << inputValStr;
        memset(inputData, 0, INPUT_DATA_BYTES);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    return 0;
}
