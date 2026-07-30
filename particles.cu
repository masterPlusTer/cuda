/*
===============================================================================
                         CUDA PARTICLE PLAYGROUND
===============================================================================

OBJETIVO DEL PROYECTO
---------------------
Este programa usa la GPU para simular muchas particulas al mismo tiempo.

La idea central de CUDA es esta:

    1 hilo de GPU  ->  actualiza 1 particula

Si tenemos 100.000 particulas, lanzamos aproximadamente 100.000 hilos.
La GPU distribuye esos hilos entre sus nucleos y ejecuta muchos en paralelo.

El programa realiza cuatro tareas principales:

    1. Crea las particulas en la CPU.
    2. Copia las particulas desde la RAM hacia la memoria de la GPU.
    3. Ejecuta kernels CUDA para moverlas y dibujarlas.
    4. Copia la imagen de regreso a la CPU y la guarda como BMP.

Despues genera muchos fotogramas y ejecuta FFmpeg para crear particles.mp4.

FLUJO DE MEMORIA
----------------

    CPU / RAM                           GPU / VRAM
    ------------------                  --------------------------
    hostParticles       --cudaMemcpy--> deviceParticles

                                        updateAndDrawParticles()
                                                 |
                                                 v
                                        acumuladores de color
                                                 |
                                                 v
                                        accumulationToImage()
                                                 |
                                                 v
    hostImage           <--cudaMemcpy-- deviceImage

    hostImage -> archivo BMP -> FFmpeg -> particles.mp4

MODOS DISPONIBLES
-----------------

    GRAVITY
        Las particulas caen y rebotan.

    VORTEX
        Las particulas son atraidas hacia el centro y reciben una fuerza
        perpendicular que las hace girar.

    EXPLOSION
        Las particulas salen disparadas desde el centro y reaparecen cuando
        mueren o salen de la pantalla.

NOTA IMPORTANTE
---------------
Este archivo esta pensado como material de estudio. Los comentarios son
deliberadamente extensos. El compilador los ignora por completo, porque al
parecer hasta los compiladores saben no meterse en conversaciones humanas.
===============================================================================
*/

// API principal del runtime de CUDA.
// Contiene funciones como cudaMalloc, cudaMemcpy y cudaFree.
#include "cuda_runtime.h"
// Define variables especiales disponibles dentro de los kernels,
// por ejemplo threadIdx, blockIdx, blockDim y gridDim.
#include "device_launch_parameters.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <direct.h>
#include <cerrno>

// Resolucion horizontal de cada fotograma.
constexpr int WIDTH = 1024;
// Resolucion vertical de cada fotograma.
constexpr int HEIGHT = 1024;

// Numero total de particulas.
// Cada particula sera procesada por un hilo de CUDA.
constexpr int PARTICLE_COUNT = 100000;
// Cantidad de imagenes BMP que se generaran.
// A 60 fotogramas por segundo, 240 imagenes equivalen a 4 segundos.
constexpr int FRAME_COUNT = 240;
// Numero de actualizaciones fisicas realizadas antes de guardar cada imagen.
// Aumentarlo acelera visualmente la simulacion.
constexpr int STEPS_PER_FRAME = 2;

// Constante pi usada para trabajar con angulos en radianes.
constexpr float PI = 3.14159265358979323846f;

// Cambia este valor para elegir la simulacion.
// Un enum asigna nombres legibles a valores enteros.
// Internamente:
//     GRAVITY   = 0
//     VORTEX    = 1
//     EXPLOSION = 2
enum SimulationMode
{
    GRAVITY = 0,
    VORTEX = 1,
    EXPLOSION = 2
};

// Selecciona el comportamiento de las particulas.
// Cambia VORTEX por GRAVITY o EXPLOSION para probar otros modos.
constexpr SimulationMode MODE = VORTEX;

// Un pixel BMP usa orden BGR.
// Representa un pixel de 24 bits.
//
// BMP almacena los canales en orden BGR, no RGB.
// Por eso blue aparece primero.
struct Pixel
{
    unsigned char blue;
    unsigned char green;
    unsigned char red;
};

// Datos de una particula.
// Estado completo de una particula.
//
// Posicion:
//     x, y
//
// Velocidad:
//     vx, vy
//
// Color:
//     red, green, blue
//
// life:
//     tiempo de vida usado principalmente en el modo EXPLOSION.
struct Particle
{
    float x;
    float y;

    float vx;
    float vy;

    float red;
    float green;
    float blue;

    float life;
};

// Generador aleatorio sencillo para inicializar en CPU.
// Devuelve un numero pseudoaleatorio entre 0.0 y 1.0.
//
// rand() devuelve un entero entre 0 y RAND_MAX.
// Al dividir ambos valores obtenemos una fraccion.
float random01()
{
    return static_cast<float>(std::rand()) /
           static_cast<float>(RAND_MAX);
}

// Limita un valor entre minimo y maximo.
// __device__ significa que esta funcion se ejecuta dentro de la GPU
// y solo puede ser llamada desde codigo de dispositivo.
//
// En esta version no es esencial, pero sirve como ejemplo de funcion auxiliar
// disponible para kernels CUDA.
__device__ float clampFloat(float value, float minimum, float maximum)
{
    return fminf(fmaxf(value, minimum), maximum);
}

// Inicializa las particulas en la CPU.
// Inicializa las particulas en la CPU.
//
// Todavia no usamos CUDA aqui. Las particulas se preparan primero en la RAM.
// Luego main() las copia a la memoria de la GPU.
//
// El vector se pasa por referencia para modificar el vector original sin copiarlo.
void initializeParticles(
    std::vector<Particle>& particles,
    SimulationMode mode)
{
    const float centerX = WIDTH * 0.5f;
    const float centerY = HEIGHT * 0.5f;

    for (int i = 0; i < PARTICLE_COUNT; ++i)
    {
        Particle p{};

        float angle = random01() * 2.0f * PI;
        float radius = sqrtf(random01()) * 350.0f;

        if (mode == GRAVITY)
        {
            p.x = random01() * static_cast<float>(WIDTH);
            p.y = random01() * 180.0f;

            p.vx = (random01() - 0.5f) * 1.5f;
            p.vy = random01() * 2.0f;

            p.red = 0.35f + random01() * 0.30f;
            p.green = 0.55f + random01() * 0.35f;
            p.blue = 0.90f;
        }
        else if (mode == VORTEX)
        {
            p.x = centerX + cosf(angle) * radius;
            p.y = centerY + sinf(angle) * radius;

            // Velocidad tangencial: perpendicular al radio.
            float speed = 0.5f + random01() * 2.0f;
            p.vx = -sinf(angle) * speed;
            p.vy = cosf(angle) * speed;

            p.red = 0.35f + 0.65f * random01();
            p.green = 0.15f + 0.55f * random01();
            p.blue = 0.75f + 0.25f * random01();
        }
        else
        {
            // Explosion desde una pequeña region central.
            float startRadius = random01() * 15.0f;

            p.x = centerX + cosf(angle) * startRadius;
            p.y = centerY + sinf(angle) * startRadius;

            float speed = 1.0f + random01() * 6.0f;
            p.vx = cosf(angle) * speed;
            p.vy = sinf(angle) * speed;

            p.red = 1.0f;
            p.green = 0.25f + 0.75f * random01();
            p.blue = 0.05f + 0.25f * random01();
        }

        p.life = random01();
        particles[i] = p;
    }
}

// Limpia los acumuladores de color para comenzar un nuevo fotograma.
// __global__ indica que esta funcion es un kernel.
//
// Un kernel:
//     - se inicia desde la CPU;
//     - se ejecuta en la GPU;
//     - es ejecutado simultaneamente por muchos hilos.
//
// Este kernel limpia los acumuladores de color antes de dibujar un fotograma.
__global__ void clearAccumulation(
    unsigned int* red,
    unsigned int* green,
    unsigned int* blue,
    int pixelCount)
{
    // Calculamos el indice global del hilo.
    //
    // blockIdx.x  = numero del bloque actual
    // blockDim.x  = cantidad de hilos por bloque
    // threadIdx.x = posicion del hilo dentro del bloque
    //
    // Ejemplo:
    //     bloque 3, 256 hilos por bloque, hilo 10
    //
    //     index = 3 * 256 + 10 = 778
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= pixelCount)
    {
        return;
    }

    red[index] = 0;
    green[index] = 0;
    blue[index] = 0;
}

// Actualiza una particula y acumula su color en la imagen.
// Kernel principal de la simulacion.
//
// Cada hilo:
//     1. Lee una particula.
//     2. Modifica su velocidad.
//     3. Actualiza su posicion.
//     4. Guarda el nuevo estado.
//     5. Suma el color de la particula al pixel correspondiente.
//
// Como varios hilos pueden intentar escribir en el mismo pixel,
// usamos atomicAdd para evitar condiciones de carrera.
__global__ void updateAndDrawParticles(
    Particle* particles,
    int particleCount,
    unsigned int* redAccum,
    unsigned int* greenAccum,
    unsigned int* blueAccum,
    int width,
    int height,
    int mode)
{
    // Calculamos el indice global del hilo.
    //
    // blockIdx.x  = numero del bloque actual
    // blockDim.x  = cantidad de hilos por bloque
    // threadIdx.x = posicion del hilo dentro del bloque
    //
    // Ejemplo:
    //     bloque 3, 256 hilos por bloque, hilo 10
    //
    //     index = 3 * 256 + 10 = 778
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= particleCount)
    {
        return;
    }

    Particle p = particles[index];

    const float centerX = width * 0.5f;
    const float centerY = height * 0.5f;

    if (mode == GRAVITY)
    {
        // Aceleracion constante hacia abajo.
        constexpr float gravity = 0.045f;
        constexpr float airResistance = 0.999f;
        constexpr float bounce = 0.72f;

        p.vy += gravity;

        p.vx *= airResistance;
        p.vy *= airResistance;

        p.x += p.vx;
        p.y += p.vy;

        if (p.x < 0.0f)
        {
            p.x = 0.0f;
            p.vx *= -bounce;
        }
        else if (p.x >= width)
        {
            p.x = width - 1.0f;
            p.vx *= -bounce;
        }

        if (p.y < 0.0f)
        {
            p.y = 0.0f;
            p.vy *= -bounce;
        }
        else if (p.y >= height)
        {
            p.y = height - 1.0f;
            p.vy *= -bounce;

            // Pierde un poco de velocidad horizontal al tocar el suelo.
            p.vx *= 0.985f;
        }
    }
    else if (mode == VORTEX)
    {
        // Vector que apunta desde la particula hacia el centro.
        //
        // Si dx es positivo, el centro esta a la derecha.
        // Si dy es positivo, el centro esta debajo.
        float dx = centerX - p.x;
        float dy = centerY - p.y;

        // Teorema de Pitagoras:
        //
        //     distancia = sqrt(dx² + dy²)
        //
        // Sumamos 1 para impedir una division entre cero cuando una particula
        // se encuentra exactamente en el centro.
        float distanceSquared = dx * dx + dy * dy + 1.0f;
        float distance = sqrtf(distanceSquared);

        // Normalizamos el vector.
        //
        // Un vector normalizado tiene longitud 1 y conserva solamente
        // la direccion.
        float nx = dx / distance;
        float ny = dy / distance;

        // Fuerza radial hacia el centro.
        float attraction = 0.035f;

        // Fuerza perpendicular para mantener la rotacion.
        float swirl = 0.060f;

        // La parte nx, ny atrae la particula hacia el centro.
        //
        // La parte -ny, nx es perpendicular al vector radial:
        //
        //     radial       = ( nx,  ny)
        //     perpendicular= (-ny,  nx)
        //
        // Esa fuerza perpendicular es la que genera el giro.
        p.vx += nx * attraction - ny * swirl;
        p.vy += ny * attraction + nx * swirl;

        // Friccion suave para evitar que la energia crezca sin limite.
        p.vx *= 0.9985f;
        p.vy *= 0.9985f;

        p.x += p.vx;
        p.y += p.vy;

        // Si una particula sale, reaparece por el lado opuesto.
        if (p.x < 0.0f) p.x += width;
        if (p.x >= width) p.x -= width;
        if (p.y < 0.0f) p.y += height;
        if (p.y >= height) p.y -= height;
    }
    else
    {
        // Explosion: movimiento libre con gravedad y resistencia.
        constexpr float gravity = 0.012f;

        p.vy += gravity;

        p.vx *= 0.999f;
        p.vy *= 0.999f;

        p.x += p.vx;
        p.y += p.vy;

        p.life -= 0.0015f;

        // Cuando muere o sale de pantalla, renace en el centro.
        bool outside =
            p.x < 0.0f || p.x >= width ||
            p.y < 0.0f || p.y >= height;

        if (p.life <= 0.0f || outside)
        {
            // Semilla pseudoaleatoria derivada del indice y de la posicion.
            float seed = sinf(index * 12.9898f + p.x * 0.17f + p.y * 0.31f);
            float fraction = seed - floorf(seed);

            float angle = fraction * 2.0f * PI;
            float speed = 1.0f + 6.0f * fabsf(sinf(index * 0.0137f));

            p.x = centerX;
            p.y = centerY;

            p.vx = cosf(angle) * speed;
            p.vy = sinf(angle) * speed;

            p.life = 0.5f + 0.5f * fabsf(cosf(index * 0.001f));
        }
    }

    // Guardamos el estado actualizado.
    particles[index] = p;

    int pixelX = static_cast<int>(p.x);
    int pixelY = static_cast<int>(p.y);

    if (
        pixelX >= 0 && pixelX < width &&
        pixelY >= 0 && pixelY < height)
    {
        int pixelIndex = pixelY * width + pixelX;

        // Escalamos el color antes de sumarlo.
        // atomicAdd evita perder actualizaciones si varias particulas
        // caen sobre el mismo pixel.
        unsigned int r = static_cast<unsigned int>(p.red * 42.0f);
        unsigned int g = static_cast<unsigned int>(p.green * 42.0f);
        unsigned int b = static_cast<unsigned int>(p.blue * 42.0f);

        // atomicAdd realiza una suma indivisible.
        //
        // Sin atomicAdd, dos hilos podrian leer el mismo valor, sumarle su
        // color y sobrescribirse mutuamente. Ese problema se llama condicion
        // de carrera.
        atomicAdd(&redAccum[pixelIndex], r);
        atomicAdd(&greenAccum[pixelIndex], g);
        atomicAdd(&blueAccum[pixelIndex], b);
    }
}

// Convierte los acumuladores enteros en pixeles BGR.
// Convierte los acumuladores de color en una imagen BMP.
//
// Los acumuladores usan unsigned int porque muchas particulas pueden coincidir
// en un mismo pixel. Al final limitamos cada canal al rango 0..255.
__global__ void accumulationToImage(
    const unsigned int* redAccum,
    const unsigned int* greenAccum,
    const unsigned int* blueAccum,
    Pixel* image,
    int width,
    int height)
{
    // Este kernel usa una cuadricula bidimensional de hilos.
    //
    // Cada hilo representa exactamente un pixel de la imagen.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
    {
        return;
    }

    int index = y * width + x;

    // Fondo radial muy oscuro.
    float dx = (x - width * 0.5f) / static_cast<float>(width);
    float dy = (y - height * 0.5f) / static_cast<float>(height);
    float distance = sqrtf(dx * dx + dy * dy);

    float background = fmaxf(0.0f, 0.035f - distance * 0.03f);

    unsigned int base = static_cast<unsigned int>(background * 255.0f);

    unsigned int r = redAccum[index] + base;
    unsigned int g = greenAccum[index] + base;
    unsigned int b = blueAccum[index] + base * 2;

    image[index].red =
        static_cast<unsigned char>(r > 255 ? 255 : r);

    image[index].green =
        static_cast<unsigned char>(g > 255 ? 255 : g);

    image[index].blue =
        static_cast<unsigned char>(b > 255 ? 255 : b);
}

// Estas estructuras representan exactamente los encabezados binarios BMP.
//
// pack(1) impide que el compilador agregue bytes de relleno entre campos.
// Si hubiera relleno, el archivo BMP quedaria corrupto.
#pragma pack(push, 1)

struct BMPFileHeader
{
    unsigned short fileType = 0x4D42;
    unsigned int fileSize = 0;
    unsigned short reserved1 = 0;
    unsigned short reserved2 = 0;
    unsigned int pixelOffset = 54;
};

struct BMPInfoHeader
{
    unsigned int headerSize = 40;
    int width = 0;
    int height = 0;
    unsigned short planes = 1;
    unsigned short bitsPerPixel = 24;
    unsigned int compression = 0;
    unsigned int imageSize = 0;
    int horizontalResolution = 2835;
    int verticalResolution = 2835;
    unsigned int colorsUsed = 0;
    unsigned int importantColors = 0;
};

#pragma pack(pop)

// Guarda una imagen BMP de 24 bits.
// Guarda en disco una imagen BMP de 24 bits.
//
// BMP almacena primero la ultima fila de la imagen.
// Por eso el bucle recorre y desde height - 1 hasta 0.
bool saveBMP(
    const char* filename,
    const Pixel* image,
    int width,
    int height)
{
    FILE* file = nullptr;

    if (fopen_s(&file, filename, "wb") != 0 || file == nullptr)
    {
        std::fprintf(stderr, "No se pudo crear %s\n", filename);
        return false;
    }

    int rowSize = ((width * 3 + 3) / 4) * 4;
    int padding = rowSize - width * 3;

    BMPFileHeader fileHeader;
    BMPInfoHeader infoHeader;

    infoHeader.width = width;
    infoHeader.height = height;
    infoHeader.imageSize = rowSize * height;

    fileHeader.fileSize =
        fileHeader.pixelOffset +
        infoHeader.imageSize;

    std::fwrite(&fileHeader, sizeof(fileHeader), 1, file);
    std::fwrite(&infoHeader, sizeof(infoHeader), 1, file);

    unsigned char paddingBytes[3] = { 0, 0, 0 };

    // BMP guarda las filas desde abajo hacia arriba.
    for (int y = height - 1; y >= 0; --y)
    {
        const Pixel* row = image + y * width;

        std::fwrite(row, sizeof(Pixel), width, file);

        if (padding > 0)
        {
            std::fwrite(paddingBytes, 1, padding, file);
        }
    }

    std::fclose(file);
    return true;
}

// Comprueba y muestra errores de CUDA.
// Funcion auxiliar para comprobar errores de CUDA.
//
// Las funciones de CUDA devuelven cudaSuccess cuando todo sale bien.
// Si ocurre un error, mostramos un mensaje comprensible.
bool checkCuda(cudaError_t error, const char* operation)
{
    if (error == cudaSuccess)
    {
        return true;
    }

    std::fprintf(
        stderr,
        "%s fallo: %s\n",
        operation,
        cudaGetErrorString(error)
    );

    return false;
}

const char* modeName(SimulationMode mode)
{
    switch (mode)
    {
    case GRAVITY:
        return "GRAVITY";

    case VORTEX:
        return "VORTEX";

    case EXPLOSION:
        return "EXPLOSION";

    default:
        return "UNKNOWN";
    }
}

// Punto de entrada del programa.
//
// main() coordina CPU, GPU, archivos BMP y FFmpeg.
int main()
{
    std::printf("CUDA Particle Playground\n");
    std::printf("Modo: %s\n", modeName(MODE));
    std::printf("Particulas: %d\n", PARTICLE_COUNT);
    std::printf("Fotogramas: %d\n\n", FRAME_COUNT);

    // Fijamos la semilla aleatoria.
    //
    // Usar siempre 7 hace que la simulacion comience de la misma forma
    // en cada ejecucion. Cambiarla produce otra distribucion inicial.
    std::srand(7);

    // Crea la carpeta de salida sin necesitar C++17.
    // _mkdir devuelve 0 si la crea correctamente.
    // Si ya existe, errno sera EEXIST y podemos continuar.
    if (_mkdir("frames") != 0 && errno != EEXIST)
    {
        std::fprintf(
            stderr,
            "No se pudo crear la carpeta frames.\n"
        );

        return 1;
    }

    // Numero total de pixeles.
    //
    // 1024 * 1024 = 1.048.576 pixeles.
    const int pixelCount = WIDTH * HEIGHT;

    const std::size_t particleBytes =
        static_cast<std::size_t>(PARTICLE_COUNT) *
        sizeof(Particle);

    const std::size_t pixelBytes =
        static_cast<std::size_t>(pixelCount) *
        sizeof(Pixel);

    const std::size_t accumulationBytes =
        static_cast<std::size_t>(pixelCount) *
        sizeof(unsigned int);

    // Memoria del lado CPU.
    //
    // El prefijo host significa memoria principal o RAM.
    std::vector<Particle> hostParticles(PARTICLE_COUNT);
    std::vector<Pixel> hostImage(pixelCount);

    initializeParticles(hostParticles, MODE);

    // Punteros a memoria de la GPU.
    //
    // El prefijo device significa memoria del dispositivo, es decir, VRAM.
    Particle* deviceParticles = nullptr;
    Pixel* deviceImage = nullptr;

    unsigned int* deviceRedAccum = nullptr;
    unsigned int* deviceGreenAccum = nullptr;
    unsigned int* deviceBlueAccum = nullptr;

    if (!checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&deviceParticles),
            particleBytes
        ),
        "cudaMalloc particles"))
    {
        return 1;
    }

    if (!checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&deviceImage),
            pixelBytes
        ),
        "cudaMalloc image"))
    {
        cudaFree(deviceParticles);
        return 1;
    }

    if (!checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&deviceRedAccum),
            accumulationBytes
        ),
        "cudaMalloc red accumulation"))
    {
        cudaFree(deviceImage);
        cudaFree(deviceParticles);
        return 1;
    }

    if (!checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&deviceGreenAccum),
            accumulationBytes
        ),
        "cudaMalloc green accumulation"))
    {
        cudaFree(deviceRedAccum);
        cudaFree(deviceImage);
        cudaFree(deviceParticles);
        return 1;
    }

    if (!checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&deviceBlueAccum),
            accumulationBytes
        ),
        "cudaMalloc blue accumulation"))
    {
        cudaFree(deviceGreenAccum);
        cudaFree(deviceRedAccum);
        cudaFree(deviceImage);
        cudaFree(deviceParticles);
        return 1;
    }

    if (!checkCuda(
        cudaMemcpy(
            deviceParticles,
            hostParticles.data(),
            particleBytes,
            cudaMemcpyHostToDevice
        ),
        "cudaMemcpy particles to device"))
    {
        // Liberamos toda la memoria reservada en la GPU.
    //
    // No hacerlo provocaria una fuga de memoria hasta que termine el proceso.
    cudaFree(deviceBlueAccum);
        cudaFree(deviceGreenAccum);
        cudaFree(deviceRedAccum);
        cudaFree(deviceImage);
        cudaFree(deviceParticles);
        return 1;
    }

    // Cada bloque contendra 256 hilos.
    //
    // 256 es un valor comun porque es multiplo de 32.
    // NVIDIA agrupa los hilos en grupos de 32 llamados warps.
    constexpr int particleThreads = 256;

    // Division redondeada hacia arriba.
    //
    // Necesitamos bloques suficientes para cubrir todas las particulas,
    // incluso cuando PARTICLE_COUNT no sea divisible exactamente por 256.
    int particleBlocks =
        (PARTICLE_COUNT + particleThreads - 1) /
        particleThreads;

    int clearBlocks =
        (pixelCount + particleThreads - 1) /
        particleThreads;

    // Bloque bidimensional de 16 x 16 hilos.
    //
    // Cada bloque procesa una region de 256 pixeles.
    dim3 imageThreads(16, 16);

    dim3 imageBlocks(
        (WIDTH + imageThreads.x - 1) / imageThreads.x,
        (HEIGHT + imageThreads.y - 1) / imageThreads.y
    );

    for (int frame = 0; frame < FRAME_COUNT; ++frame)
    {
        // Sintaxis especial de lanzamiento CUDA:
        //
        //     kernel<<<cantidadDeBloques, hilosPorBloque>>>(argumentos)
        //
        // Primero ponemos todos los acumuladores de color en cero.
        clearAccumulation<<<clearBlocks, particleThreads>>>(
            deviceRedAccum,
            deviceGreenAccum,
            deviceBlueAccum,
            pixelCount
        );

        for (int step = 0; step < STEPS_PER_FRAME; ++step)
        {
            // Actualizamos y dibujamos todas las particulas.
            //
            // Este kernel se ejecuta STEPS_PER_FRAME veces antes de guardar
            // el fotograma.
            updateAndDrawParticles<<<particleBlocks, particleThreads>>>(
                deviceParticles,
                PARTICLE_COUNT,
                deviceRedAccum,
                deviceGreenAccum,
                deviceBlueAccum,
                WIDTH,
                HEIGHT,
                static_cast<int>(MODE)
            );
        }

        // Convertimos los acumuladores enteros en pixeles BGR.
        accumulationToImage<<<imageBlocks, imageThreads>>>(
            deviceRedAccum,
            deviceGreenAccum,
            deviceBlueAccum,
            deviceImage,
            WIDTH,
            HEIGHT
        );

        cudaError_t error = cudaGetLastError();

        if (!checkCuda(error, "Lanzamiento de kernel"))
        {
            break;
        }

        // Los kernels se lanzan de manera asincrona.
        //
        // cudaDeviceSynchronize obliga a la CPU a esperar hasta que la GPU
        // termine. Tambien permite detectar errores ocurridos durante el kernel.
        if (!checkCuda(
            cudaDeviceSynchronize(),
            "Ejecucion de kernel"))
        {
            break;
        }

        // Copiamos la imagen terminada desde la VRAM hacia la RAM.
        if (!checkCuda(
            cudaMemcpy(
                hostImage.data(),
                deviceImage,
                pixelBytes,
                cudaMemcpyDeviceToHost
            ),
            "cudaMemcpy image to host"))
        {
            break;
        }

        char filename[256];

        sprintf_s(
            filename,
            "frames/frame_%04d.bmp",
            frame
        );

        if (!saveBMP(
            filename,
            hostImage.data(),
            WIDTH,
            HEIGHT))
        {
            break;
        }

        std::printf(
            "\rGenerando fotograma %d de %d...",
            frame + 1,
            FRAME_COUNT
        );

        std::fflush(stdout);
    }

    std::printf("\n\nSecuencia terminada.\n");
    std::printf("Creando video particles.mp4 con FFmpeg...\n");

    // El programa ejecuta FFmpeg automaticamente.
    // FFmpeg debe estar instalado y disponible en PATH.
    const char* ffmpegCommand =
        "ffmpeg -y "
        "-framerate 60 "
        "-i frames/frame_%04d.bmp "
        "-c:v libx264 "
        "-pix_fmt yuv420p "
        "particles.mp4";

    // system() ejecuta un comando del sistema operativo.
    //
    // FFmpeg debe estar instalado y disponible en PATH.
    int ffmpegResult = std::system(ffmpegCommand);

    if (ffmpegResult == 0)
    {
        std::printf(
            "\nTodo fue generado correctamente:\n"
            "- frames/frame_0000.bmp ...\n"
            "- particles.mp4\n"
        );
    }
    else
    {
        std::fprintf(
            stderr,
            "\nNo se pudo crear particles.mp4.\n"
            "Las imagenes BMP si quedaron guardadas en la carpeta frames.\n"
            "Comprueba que FFmpeg este instalado y agregado a PATH.\n"
        );
    }

    // Liberamos toda la memoria reservada en la GPU.
    //
    // No hacerlo provocaria una fuga de memoria hasta que termine el proceso.
    cudaFree(deviceBlueAccum);
    cudaFree(deviceGreenAccum);
    cudaFree(deviceRedAccum);
    cudaFree(deviceImage);
    cudaFree(deviceParticles);

    return ffmpegResult == 0 ? 0 : 1;
}
