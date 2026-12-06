/***************************************************************************************************************
Aula-31-iniciante:
Autor: Marcos Roberto Braga.
Aluno: Pedro Henrique Cerqueira Braga.
Data: 22/03/2024.
MCU utilizada no protoboard(PIC16F876A).
Descrição: Redes neurais.(Simulando uma rede com um neurônio(Aprendizagem do mesmo)
****************************************************************************************************************
                   _         _                 _
                  / \  _   _| | __ _ ___    __| | ___ 
                 / _ \| | | | |/ _` / __|  / _` |/ _ \
                / ___ \ |_| | | (_| \__ \ | (_| |  __/
               /_/   \_\__,_|_|\__,_|___/  \__,_|\___|
                                       
                                                  /\/|  __  /\/|   ___       
 _ __  _ __ ___   __ _ _ __ __ _ _ __ ___   __ _ |/\/ _/ _)|/\/   / ,_\ ___  
| '_ \| '__/ _ \ / _` | '__/ _` | '_ ` _ \ / _` | /_\/ \ \  /_\ _| |_  / _ \ 
| |_) | | | (_) | (_| | | | (_| | | | | | | (_| |/ _ \ \\ \/ _ \ | |__| (_) |
| .__/|_|  \___/ \__, |_|  \__,_|_| |_| |_|\__,_/_/ \_\ \_/_/ \_(_,____\___/ 
|_|              |___/                               (__/  

'**************************************************************************************************************/
//***************************************Includes***************************************************************
#include <main.h>
#include <math.h>
//***************************************Carga na eeprom interna na inicialização*******************************

//***************************************Macros*****************************************************************
#define sig 0                            // sig = 1 função ativada, 0 desativada.
#define act 1                            // act = 1 função ativada, 0 desativada.
//***************************************Definição do hardware(I/Os)********************************************
#byte portb = 0x06
#byte trisb = 0x86
#bit d_out_pin_real = trisb.0
#bit out_pin_real = portb.0
#bit d_input_pin_real = trisb.1
#bit input_pin_real = portb.1
#bit d_out_pin_desare = trisb.2
#bit out_pin_desare = portb.2
#bit d_input_pin_desare = trisb.3
#bit input_pin_desare = portb.3
//***************************************Controle geral interrupção*********************************************

//***************************************Variáveis**************************************************************
float input = 0;                         //Entrada real.(Bit).
float output = 0;                        //Saída real.(Bit).
float output_desare = 0;                 //Saída desejada.(Bit).
float input_weight = 0.3;                //Peso da entrada(Sinapce).
float error = 0;                         //Taxa de erro para correção.
float learning_rate = 0.01;              //Taxa de aprendizado do neurônio.
float bias_weight = 0.3;                 //Peso bias(Correção de multiplicação por 0).
int32 interation = 0;                    //Contador de interações até aprendizado.
int1 stop = 0;                           //Flag de parada(Error = 0).
//***************************************Constantes*************************************************************
int1 const bias = 1;                     //Neurônio virtual(Correção de multiplicação por 0).
int16 const tempo = 100;                 //Tempo no loop de interações.
int16 const tempo_inicial = 1500;        //Mostra configuração de entradas por mais tempo.
//***************************************Definições*************************************************************

//***************************************Funções****************************************************************
//Função sigmoid/////////////////////////Bytes de entrada.
#if sig
float activation(float x) {
      return 1.0 / (1.0 + exp(-x));      
}
#endif
///////////////////////////////////////// 
float soma(){
     //Somatoria 
     return (input*input_weight)+(bias*bias_weight);
}
/////////////////////////////////////////Bit de entrada.
#if act
float activation(float x){
     if(x>=0) return x=1;
     else return x=0;
}
#endif
//***************************************Vetor de interrupção***************************************************

//***************************************Principal(Main)********************************************************
void main(void)
{   
//***********Configura hardware***********
   d_out_pin_real = 0;d_input_pin_real = 1;d_out_pin_desare = 0;d_input_pin_desare = 1;
//***********Configura saída desejavel****   
   (float)output_desare = input_pin_desare;     
    out_pin_real = input_pin_real;
    delay_ms(tempo_inicial);
   while(true)
   {    
//****************************************
  // Fluxo do programa.
     //Simula entrada de valores negativos e positivos(Testa neurônio virtual(Multiplicação por 0)).
     //(float)input = -1;                   //Entrada analógica(Neurônio)função sigmoid.
     //***********************************
     (float)input = input_pin_real;       //Entrada binária.(Neurônio)
     //***********************************
     out_pin_desare = (float)Output_desare;
     fprintf(host,"Input = %f\n\r",input);     
     output = activation(soma());          
     error = output_desare - output;
     fprintf(host,"Error = %f\n\r",error);
     interation++;
     fprintf(host,"Interation = %Lu\n\r",interation);
     if(error != 0){
        input_weight += (learning_rate*input*error);
        bias_weight += (learning_rate*bias*error);
     }
     fprintf(host,"Input_weight = %f\n\r",input_weight);
     fprintf(host,"Bias_weight = %f\n\r",bias_weight);
     fprintf(host,"Output_real = %f\n\r",output);
     input_pin_real = (float)input;
     stop = (float)error;
     if(stop==0){
           fputs("###################",host);
           fprintf(host,"Output_real = %f\n\r",output);
           fprintf(host,"Output_desare = %f\n\r",Output_desare);
           fputs("###################",host);
           out_pin_desare = (float)Output_desare;
           out_pin_real = (float)Output_desare;
           while(TRUE){;}
           }
     delay_ms(tempo);      
   }    
//****************************************   
}
//*************************************Fim da aplicação*********************************************************
