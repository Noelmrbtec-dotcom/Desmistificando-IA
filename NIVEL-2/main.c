/***************************************************************************************************************
Aula-32 (Nivel 2):
Autor: Marcos Roberto Braga.
Aluno: Pedro Henrique Cerqueira Braga.
Data: 01/08/2024.
MCU utilizada: PIC16F876A (Proteus).
Descrição: Redes neurais - Nivel 2 (MLP 2-2-1).
           Simulando uma rede multicamadas com camada oculta para resolver o problema XOR.
           Implementa Forward Pass, Backpropagation (Regra Delta Generalizada), Momentum,
           Multi-start (para fugir de mínimos locais) e persistência de pesos na EEPROM.
           Otimizado para Cristal de 20MHz e Serial 115200 bps.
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

//***************************************Macros*****************************************************************
// Parametros de aprendizado da rede
#define LR              0.3       // Taxa de aprendizado (Learning Rate)
#define MOMENTUM        0.8       // Fator de inércia para acelerar a convergência e evitar oscilações
#define MAX_EPOCHS      3000      // Limite máximo de épocas por tentativa de treino
#define MAX_ATTEMPTS    10        // Número máximo de reinicializações (multi-start) caso caia em mínimo local
#define ERR_THRESHOLD   0.01      // Critério de parada: erro quadrático total abaixo deste valor
//#define ERR_THRESHOLD 0.0001   // era 0.01(Refinamento na aprendizagem(Mais demorado!!!)

// Mapa da EEPROM interna
#define EE_MAGIC        0x00      // Endereço do byte mágico de validação
#define EE_MAGIC_VAL    0x5A      // Valor mágico (se lido diferente, indica que a EEPROM está vazia/inválida)
#define EE_BASE         1         // Endereço inicial onde os pesos começam a ser gravados

//***************************************Definição do hardware(I/Os)********************************************
#byte portb = 0x06
#byte trisb = 0x86

#bit d_out_pin_real = trisb.0     // Pino RB0 configurado como saída (LED da Saída Real)
#bit out_pin_real   = portb.0     // Estado da Saída Real (0 ou 1)

#bit d_input_x      = trisb.1     // Pino RB1 configurado como entrada (Chave X)
#bit input_x        = portb.1     // Leitura da chave X (0 ou 1)

#bit d_input_y      = trisb.2     // Pino RB2 configurado como entrada (Chave Y)
#bit input_y        = portb.2     // Leitura da chave Y (0 ou 1)

//***************************************Variáveis da Rede******************************************************
// Pesos da camada de entrada para a camada oculta (2 entradas x 2 neurônios ocultos)
float W1[2][2];                   // W1[entrada][neuronio_oculto]
float B1[2];                      // Bias dos 2 neurônios ocultos

// Pesos da camada oculta para a camada de saída (2 neurônios ocultos x 1 saída)
float W2[2];                      // W2[neuronio_oculto]
float B2;                         // Bias do neurônio de saída

// Velocidades para o algoritmo de Momentum (mesma dimensão dos pesos/biases)
float vW1[2][2];
float vB1[2];
float vW2[2];
float vB2;

// Variáveis de fluxo do neurônio (Forward / Backward)
float x[2];                       // Vetor de entradas atuais [X, Y]
float h[2];                       // Ativações da camada oculta (Hidden)
float o;                          // Ativação da saída (Output)
float desired;                    // Saída desejada para o padrão atual
float error;                      // Erro instantâneo (Desejado - Real)
float total_error;                // Erro quadrático acumulado da época

// Controle de iterações e gerador pseudoaleatório
long epoch = 0;                   // Contador de épocas
unsigned long rng = 12345;        // Semente do LCG (Linear Congruential Generator) para pesos aleatórios

//***************************************Funções de EEPROM******************************************************
// Grava um float (4 bytes) na EEPROM interna byte a byte
void ee_write_float(int addr, float v){
    char *p = (char*)&v;
    int i;
    for(i = 0; i < 4; i++){
        write_eeprom(addr + i, p[i]);
    }
}

// Lê um float (4 bytes) da EEPROM interna byte a byte
float ee_read_float(int addr){
    float v;
    char *p = (char*)&v;
    int i;
    for(i = 0; i < 4; i++){
        p[i] = read_eeprom(addr + i);
    }
    return v;
}

// Salva todos os 9 parâmetros (pesos + biases) e grava o byte mágico de validação
void save_weights(){
    ee_write_float(EE_BASE + 0,  W1[0][0]);
    ee_write_float(EE_BASE + 4,  W1[0][1]);
    ee_write_float(EE_BASE + 8,  W1[1][0]);
    ee_write_float(EE_BASE + 12, W1[1][1]);
    ee_write_float(EE_BASE + 16, B1[0]);
    ee_write_float(EE_BASE + 20, B1[1]);
    ee_write_float(EE_BASE + 24, W2[0]);
    ee_write_float(EE_BASE + 28, W2[1]);
    ee_write_float(EE_BASE + 32, B2);
    write_eeprom(EE_MAGIC, EE_MAGIC_VAL);
}

// Carrega todos os parâmetros da EEPROM para a RAM
void load_weights(){
    W1[0][0] = ee_read_float(EE_BASE + 0);
    W1[0][1] = ee_read_float(EE_BASE + 4);
    W1[1][0] = ee_read_float(EE_BASE + 8);
    W1[1][1] = ee_read_float(EE_BASE + 12);
    B1[0]    = ee_read_float(EE_BASE + 16);
    B1[1]    = ee_read_float(EE_BASE + 20);
    W2[0]    = ee_read_float(EE_BASE + 24);
    W2[1]    = ee_read_float(EE_BASE + 28);
    B2       = ee_read_float(EE_BASE + 32);
}

//***************************************Funções Matemáticas e da Rede******************************************
// Função de ativação Sigmoid (obrigatória para Backpropagation, pois é derivável)
float sigmoid(float z){
    return 1.0 / (1.0 + exp(-z));
}

// Gera um número pseudoaleatório entre -1.0 e +1.0 para inicialização dos pesos
float rand_weight(){
    rng = rng * 1103515245UL + 12345UL;
    return (((float)((rng >> 16) & 0x7FFF)) / 16384.0) - 1.0;
}

// Inicialização da rede.
// Na tentativa 0 usa pesos fixos; nas demais usa valores pseudoaleatórios (multi-start).
// Também zera as velocidades do Momentum e quebra a simetria entre os neurônios ocultos.
void init_network(int attempt){
    int i, j;
    if(attempt == 0){
        W1[0][0] = 0.5;  W1[0][1] = 0.3;
        W1[1][0] = 0.2;  W1[1][1] = 0.7;
        B1[0]    = 0.1;  B1[1]    = -0.1;
        W2[0]    = 0.4;  W2[1]    = 0.6;
        B2       = 0.0;
    } else {
        for(i = 0; i < 2; i++){
            B1[i] = rand_weight();
            W2[i] = rand_weight();
            for(j = 0; j < 2; j++){
                W1[i][j] = rand_weight();
            }
        }
        B2 = rand_weight();
    }

    // Zera acumuladores de velocidade (Momentum)
    for(i = 0; i < 2; i++){
        vB1[i] = 0;
        vW2[i] = 0;
        for(j = 0; j < 2; j++){
            vW1[i][j] = 0;
        }
    }
    vB2 = 0;
}

// Forward Pass (Propagação Direta):
// Calcula a somatória ponderada + bias e aplica a Sigmoid camada por camada.
void forward_pass(){
    int i, j;
    float sum;

    // Camada Oculta (2 neurônios)
    for(j = 0; j < 2; j++){
        sum = B1[j];
        for(i = 0; i < 2; i++){
            sum += x[i] * W1[i][j];
        }
        h[j] = sigmoid(sum);
    }

    // Camada de Saída (1 neurônio)
    sum = B2;
    for(j = 0; j < 2; j++){
        sum += h[j] * W2[j];
    }
    o = sigmoid(sum);
}

// Backpropagation (Retropropagação do Erro):
// Calcula os deltas usando a derivada da Sigmoid: f'(z) = f(z) * (1 - f(z))
// e atualiza os pesos e biases com taxa de aprendizado + Momentum.
void backprop(){
    int i, j;
    float delta_o;
    float delta_h[2];

    // 1. Delta da camada de saída
    delta_o = (desired - o) * o * (1.0 - o);

    // 2. Delta da camada oculta (distribui o erro de volta ponderado pelos pesos W2)
    for(j = 0; j < 2; j++){
        delta_h[j] = delta_o * W2[j] * h[j] * (1.0 - h[j]);
    }

    // 3. Atualização dos pesos e bias da camada de saída (com Momentum)
    for(j = 0; j < 2; j++){
        vW2[j] = MOMENTUM * vW2[j] + LR * delta_o * h[j];
        W2[j] += vW2[j];
    }
    vB2 = MOMENTUM * vB2 + LR * delta_o;
    B2 += vB2;

    // 4. Atualização dos pesos e biases da camada oculta (com Momentum)
    for(j = 0; j < 2; j++){
        for(i = 0; i < 2; i++){
            vW1[i][j] = MOMENTUM * vW1[i][j] + LR * delta_h[j] * x[i];
            W1[i][j] += vW1[i][j];
        }
        vB1[j] = MOMENTUM * vB1[j] + LR * delta_h[j];
        B1[j] += vB1[j];
    }
}

//***************************************Principal(Main)********************************************************
void main(void){
    int pattern;                  // Índice do padrão de treino (0 a 3)
    int attempt;                  // Contador de tentativas de treinamento
    int converged = 0;            // Flag de convergência bem-sucedida

    //***********Configura hardware***********
    d_out_pin_real = 0;           // RB0 como saída (LED)
    d_input_x      = 1;           // RB1 como entrada (Chave X)
    d_input_y      = 1;           // RB2 como entrada (Chave Y)

    // Tempo para estabilização inicial do circuito no Proteus
    delay_ms(1000);

    //***********Verifica se já existem pesos válidos na EEPROM***********
    if(read_eeprom(EE_MAGIC) == EE_MAGIC_VAL){
        load_weights();
        fprintf(host, "Pesos carregados da EEPROM!\r\n");
    } else {
        fprintf(host, "EEPROM invalida. Iniciando treinamento...\r\n");

        // Loop de tentativas (Multi-start): se uma inicialização não convergir, tenta outra
        for(attempt = 0; attempt < MAX_ATTEMPTS && !converged; attempt++){
            init_network(attempt);
            epoch = 0;

            // Loop de épocas de treinamento
            while(epoch < MAX_EPOCHS){
                epoch++;
                total_error = 0;

                // Percorre os 4 padrões da tabela verdade XOR:
                // pattern 0: (0,0) -> 0
                // pattern 1: (1,0) -> 1
                // pattern 2: (0,1) -> 1
                // pattern 3: (1,1) -> 0
                for(pattern = 0; pattern < 4; pattern++){
                    x[0]    = (float)(pattern & 1);
                    x[1]    = (float)((pattern >> 1) & 1);
                    desired = (float)((pattern & 1) ^ ((pattern >> 1) & 1));

                    forward_pass();
                    error = desired - o;
                    total_error += error * error;   // Erro quadrático
                    backprop();
                }

                // Critério de parada por convergência
                if(total_error < ERR_THRESHOLD) break;
            }

            // Log resumido da tentativa (impressão em inteiro escalado para alta velocidade)
            fprintf(host, "Tentativa %d: Ep=%ld ERR=%d\r\n",
                    attempt + 1, epoch, (int)(total_error * 1000));

            // Se convergiu, salva na EEPROM para memória permanente
            if(total_error < ERR_THRESHOLD){
                converged = 1;
                save_weights();
                fprintf(host, "Convergiu! Pesos salvos na EEPROM.\r\n");
            }
        }

        // Proteção caso não convirja em nenhuma tentativa
        if(!converged){
            fprintf(host, "Falha ao convergir. EEPROM NAO foi salva.\r\n");
            while(TRUE){;}
        }
    }

    //***********Mostra os resultados do XOR aprendido (Fase de Inferência)***********
    fprintf(host, "\r\n=== XOR Aprendido ===\r\n");
    for(pattern = 0; pattern < 4; pattern++){
        x[0] = (float)(pattern & 1);
        x[1] = (float)((pattern >> 1) & 1);
        forward_pass();
        fprintf(host, "%d XOR %d = %d%%\r\n",
                (int)x[0], (int)x[1], (int)(o * 100));
    }

    //***********Teste Manual via Chaves (RB1=X, RB2=Y)***********
    fprintf(host, "\r\n=== TESTE MANUAL (RB1=X, RB2=Y) ===\r\n");
    while(TRUE){
        x[0] = (float)input_x;
        x[1] = (float)input_y;
        forward_pass();

        // Converte a probabilidade da Sigmoid em decisão binária (threshold de 50%)
        out_pin_real = (o > 0.5) ? 1 : 0;

        fprintf(host, "X=%d Y=%d O=%d%% Real=%d\r\n",
                (int)x[0], (int)x[1], (int)(o * 100), (int)out_pin_real);

        delay_ms(300);
    }
}
//*************************************Fim da aplicação*********************************************************
