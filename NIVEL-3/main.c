/***************************************************************************************************************
Aula-33 (Nivel 3): MLP 2-2-1 para XOR em PONTO FIXO Q4.12 — ReLU + Saida Linear
Autor: Marcos Roberto Braga.
Aluno: Pedro Henrique Cerqueira Braga.
Data: 01/08/2024.
MCU: PIC16F876A (Proteus) - Cristal 20MHz / Serial 115200 bps

NOTA CCS C:
  int16 e int32 são UNSIGNED por padrão no CCS C!
  Para ponto fixo com valores negativos, use SEMPRE 'signed int16' e 'signed int32'.

Formato Q4.12:
  signed int16 = 1 bit sinal + 3 bits inteiros + 12 bits fracionarios
  Faixa    : -8.0 a +7.9998
  Resolucao: 1/4096 = 0.000244
***************************************************************************************************************/
/***************************************************************************************************************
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
#include <main.h>

//*************************************** Hardware (I/Os) ******************************************************
#byte portb = 0x06
#byte trisb = 0x86

#bit d_out_pin_real = trisb.0
#bit out_pin_real   = portb.0
#bit d_input_x      = trisb.1
#bit input_x        = portb.1
#bit d_input_y      = trisb.2
#bit input_y        = portb.2

//*************************************** Formato Q4.12 *******************************************************
#define Q_SHIFT     12
#define Q_HALF      2048        // 0.5 em Q4.12 (para arredondamento)
#define Q_ONE       4096        // 1.0 em Q4.12
#define W_CLAMP     16384       // +/- 4.0 em Q4.12 (limite de saturacao)

//*************************************** Parametros ***********************************************************
#define LR_Q        819         // LR = 0.2 em Q4.12
#define MOM_Q       2048        // Momentum = 0.5 em Q4.12
#define MAX_EPOCHS  500
#define MAX_ATTEMPTS 5
#define ERR_THRESHOLD 16        // erro quadratico total < 16 (0.0039 real)

//*************************************** EEPROM ***************************************************************
#define EE_MAGIC     0x00
#define EE_MAGIC_VAL 0x5E       // valor mágico -> invalida EEPROM anterior
#define EE_BASE      1

//*************************************** Variaveis (SIGNED!) *************************************************
signed int16 W1[2][2], B1[2], W2[2], B2;
signed int16 vW1[2][2], vB1[2], vW2[2], vB2;

signed int16 x[2], h[2], o, desired, error, total_error;
long epoch = 0;
unsigned long rng = 12345;

//*************************************** Macros e utilitarios *************************************************
// Multiplicacao Q4.12 com arredondamento simetrico
#define QMUL(a,b)  ((signed int16)((((signed int32)(a) * (signed int32)(b)) + Q_HALF) >> Q_SHIFT))

// Limita valor em Q4.12 entre -W_CLAMP e +W_CLAMP
signed int16 clamp_w(signed int32 v) {
    if(v >  (signed int32) W_CLAMP) return  W_CLAMP;
    if(v < -(signed int32) W_CLAMP) return -W_CLAMP;
    return (signed int16)v;
}

//*************************************** EEPROM ***************************************************************
void ee_write_int16(int addr, signed int16 v) {
    write_eeprom(addr,     (unsigned char)((v >> 8) & 0xFF));
    write_eeprom(addr + 1, (unsigned char)(v & 0xFF));
}

signed int16 ee_read_int16(int addr) {
    unsigned char hi = read_eeprom(addr);
    unsigned char lo = read_eeprom(addr + 1);
    return (signed int16)(((signed int16)hi << 8) | lo);
}

void save_weights() {
    ee_write_int16(EE_BASE + 0,  W1[0][0]);
    ee_write_int16(EE_BASE + 2,  W1[0][1]);
    ee_write_int16(EE_BASE + 4,  W1[1][0]);
    ee_write_int16(EE_BASE + 6,  W1[1][1]);
    ee_write_int16(EE_BASE + 8,  B1[0]);
    ee_write_int16(EE_BASE + 10, B1[1]);
    ee_write_int16(EE_BASE + 12, W2[0]);
    ee_write_int16(EE_BASE + 14, W2[1]);
    ee_write_int16(EE_BASE + 16, B2);
    write_eeprom(EE_MAGIC, EE_MAGIC_VAL);
}

void load_weights() {
    W1[0][0] = ee_read_int16(EE_BASE + 0);
    W1[0][1] = ee_read_int16(EE_BASE + 2);
    W1[1][0] = ee_read_int16(EE_BASE + 4);
    W1[1][1] = ee_read_int16(EE_BASE + 6);
    B1[0]    = ee_read_int16(EE_BASE + 8);
    B1[1]    = ee_read_int16(EE_BASE + 10);
    W2[0]    = ee_read_int16(EE_BASE + 12);
    W2[1]    = ee_read_int16(EE_BASE + 14);
    B2       = ee_read_int16(EE_BASE + 16);
}

//*************************************** Inicializacao ********************************************************
signed int16 rand_weight() {
    rng = rng * 1103515245UL + 12345UL;
    // Faixa [-1024, +1023] em Q4.12 => [-0.25, +0.25)
    return (signed int16)((rng >> 16) & 0x7FF) - 1024;
}

void init_network(int attempt) {
    int i, j;
    if (attempt == 0) {
        // Topologia quebrada para XOR com 2 ReLUs:
        // h0 = ReLU(0.5*(x0 - x1)), h1 = ReLU(0.5*(x1 - x0))
        // o  = 0.5*h0 + 0.5*h1 = 0.5*|x0-x1| (50% do caminho!)
        W1[0][0] =  2048;  W1[0][1] = -2048;
        W1[1][0] = -2048;  W1[1][1] =  2048;
        B1[0]    =     0;  B1[1]    =     0;
        W2[0]    =  2048;  W2[1]    =  2048;
        B2       =     0;
    } else {
        for(i = 0; i < 2; i++) {
            B1[i] = rand_weight();
            W2[i] = rand_weight();
            for(j = 0; j < 2; j++) W1[i][j] = rand_weight();
        }
        B2 = rand_weight();
    }
    for(i = 0; i < 2; i++) {
        vB1[i] = 0;
        vW2[i] = 0;
        for(j = 0; j < 2; j++) vW1[i][j] = 0;
    }
    vB2 = 0;
}

//*************************************** Forward Pass (ReLU + Linear) *****************************************
void forward_pass() {
    int i, j;
    signed int32 sum;

    // Camada oculta: ReLU
    for(j = 0; j < 2; j++) {
        sum = B1[j];
        for(i = 0; i < 2; i++) if(x[i]) sum += (signed int32)W1[i][j];
        if(sum < 0) sum = 0;                    // ReLU
        if(sum > W_CLAMP) sum = W_CLAMP;        // limite seguro
        h[j] = (signed int16)sum;
    }

    // Camada de saida: linear, limitada em [0, 1.0]
    sum = B2;
    for(j = 0; j < 2; j++) sum += (signed int32)QMUL(h[j], W2[j]);
    if(sum < 0)    sum = 0;
    if(sum > Q_ONE) sum = Q_ONE;
    o = (signed int16)sum;
}

//*************************************** Backprop (ReLU + Linear) ********************************************
void backprop() {
    int i, j;
    signed int16 delta_o, delta_h[2], lr_do, lr_dh;

    // Saida linear: derivada = 1 (limitada pelo clamp acima)
    delta_o = (signed int16)(desired - o);

    // ReLU: derivada = 1 se h > 0, senao 0
    for(j = 0; j < 2; j++) {
        if(h[j] > 0) delta_h[j] = QMUL(delta_o, W2[j]);
        else         delta_h[j] = 0;
    }

    // Atualiza camada de saida
    lr_do = QMUL(LR_Q, delta_o);
    for(j = 0; j < 2; j++) {
        vW2[j] = QMUL(MOM_Q, vW2[j]) + QMUL(lr_do, h[j]);
        W2[j]  = clamp_w((signed int32)W2[j] + (signed int32)vW2[j]);
    }
    vB2 = QMUL(MOM_Q, vB2) + lr_do;
    B2  = clamp_w((signed int32)B2 + (signed int32)vB2);

    // Atualiza camada oculta
    for(j = 0; j < 2; j++) {
        lr_dh = QMUL(LR_Q, delta_h[j]);
        for(i = 0; i < 2; i++) {
            vW1[i][j] = QMUL(MOM_Q, vW1[i][j]) + (x[i] ? lr_dh : 0);
            W1[i][j]  = clamp_w((signed int32)W1[i][j] + (signed int32)vW1[i][j]);
        }
        vB1[j] = QMUL(MOM_Q, vB1[j]) + lr_dh;
        B1[j]  = clamp_w((signed int32)B1[j] + (signed int32)vB1[j]);
    }
}

//*************************************** Principal ************************************************************
void main(void) {
    int pattern, attempt;
    int converged = 0;
    int pct;

    d_out_pin_real = 0;
    d_input_x = 1;
    d_input_y = 1;

    delay_ms(500);

    if (read_eeprom(EE_MAGIC) == EE_MAGIC_VAL) {
        load_weights();
        fprintf(host, "Pesos carregados da EEPROM (Q4.12 ReLU)!\r\n");
    } else {
        fprintf(host, "EEPROM invalida. Treinando em Q4.12 (ReLU)...\r\n");

        for(attempt = 0; attempt < MAX_ATTEMPTS && !converged; attempt++) {
            init_network(attempt);
            epoch = 0;

            while(epoch < MAX_EPOCHS) {
                epoch++;
                total_error = 0;

                for(pattern = 0; pattern < 4; pattern++) {
                    x[0] = (pattern & 1) ? Q_ONE : 0;
                    x[1] = ((pattern >> 1) & 1) ? Q_ONE : 0;
                    desired = ((pattern & 1) ^ ((pattern >> 1) & 1)) ? Q_ONE : 0;

                    forward_pass();
                    error = (signed int16)(desired - o);
                    total_error += QMUL(error, error);
                    backprop();
                }

                if((epoch % 50) == 0) {
                    fprintf(host, "  Ep=%ld ERR=%ld\r\n",
                            epoch, (signed int32)total_error);
                }

                if(total_error < ERR_THRESHOLD) break;
            }

            fprintf(host, "Tent %d: Ep=%ld ERR=%ld\r\n",
                    attempt + 1, epoch, (signed int32)total_error);

            if(total_error < ERR_THRESHOLD) {
                converged = 1;
                save_weights();
                fprintf(host, "Convergiu! Pesos salvos na EEPROM.\r\n");
            }
        }

        if(!converged) {
            fprintf(host, "Falha ao convergir.\r\n");
            while(TRUE){;}
        }
    }

    fprintf(host, "\r\n=== XOR Aprendido (ReLU Q4.12) ===\r\n");
    for(pattern = 0; pattern < 4; pattern++) {
        x[0] = (pattern & 1) ? Q_ONE : 0;
        x[1] = ((pattern >> 1) & 1) ? Q_ONE : 0;
        forward_pass();
        pct = (int)(((signed int32)o * 100L) / Q_ONE);
        fprintf(host, "%d XOR %d = %d%%\r\n",
                pattern & 1, (pattern >> 1) & 1, pct);
    }

    fprintf(host, "\r\n=== TESTE MANUAL (RB1=X, RB2=Y) ===\r\n");
    while(TRUE) {
        x[0] = input_x ? Q_ONE : 0;
        x[1] = input_y ? Q_ONE : 0;
        forward_pass();
        out_pin_real = (o > Q_HALF) ? 1 : 0;
        pct = (int)(((signed int32)o * 100L) / Q_ONE);
        fprintf(host, "X=%d Y=%d O=%d%% Real=%d\r\n",
                input_x, input_y, pct, out_pin_real);
        delay_ms(300);
    }
}
//*************************************Fim da aplicacao*********************************************************
