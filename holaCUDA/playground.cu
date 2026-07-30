/*
============================================================
CUDA PLAYGROUND COMENTADO
============================================================

Este archivo conserva el funcionamiento del programa original,
pero añade comentarios didacticos para estudiar CUDA, matematicas
y generacion de imagenes.

MAPA DE CASILLAS:

0  Gradiente        1  Ajedrez
2  Coordenadas      3  Distancia
4  Ondas            5  Circulos concentricos
6  Espiral          7  Ruido
8  Plasma           9  Julia
10 Mandelbrot       11 Mapa de calor
12 Cuadricula       13 Radar
14 Esfera           15 Interferencia

REGLA DE EXPERIMENTACION:

1. Cambia un solo numero.
2. Compila.
3. Ejecuta.
4. Compara la imagen anterior con la nueva.
5. Anota que produjo el cambio.
============================================================
*/

// API principal de CUDA: memoria, copias y errores.
#include "cuda_runtime.h"
// Variables especiales de hilos y bloques.
#include "device_launch_parameters.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>

// Dimensiones de la imagen final.
constexpr int WIDTH = 1024;
constexpr int HEIGHT = 1024;

// La imagen se divide en una cuadricula de 4 x 4.
constexpr int GRID_COLUMNS = 4;
constexpr int GRID_ROWS = 4;

// Cada casilla mide 256 x 256 pixeles.
constexpr int TILE_WIDTH = WIDTH / GRID_COLUMNS;
constexpr int TILE_HEIGHT = HEIGHT / GRID_ROWS;

constexpr float PI = 3.14159265358979323846f;

// BMP usa orden BGR: azul, verde y rojo.
struct Pixel
{
    unsigned char blue;
    unsigned char green;
    unsigned char red;
};

// Convierte un valor entre 0.0 y 1.0 en un byte entre 0 y 255.
// __device__ significa que esta funcion se ejecuta en la GPU.
__device__ unsigned char toByte(float value)
{
    value = fminf(fmaxf(value, 0.0f), 1.0f);

    return static_cast<unsigned char>(value * 255.0f);
}

// Construye un Pixel a partir de componentes RGB normalizados.
// Ejemplo: makeColor(1.0f, 0.0f, 0.0f) produce rojo.
__device__ Pixel makeColor(float red, float green, float blue)
{
    Pixel color;

    color.red = toByte(red);
    color.green = toByte(green);
    color.blue = toByte(blue);

    return color;
}

// Generador pseudoaleatorio sencillo basado en las coordenadas.
// Siempre devuelve el mismo valor para la misma pareja (x, y).
__device__ float pseudoRandom(int x, int y)
{
    float value =
        sinf(
            static_cast<float>(x) * 12.9898f +
            static_cast<float>(y) * 78.233f
        ) *
        43758.5453f;

    return value - floorf(value);
}

// EFECTO 0: GRADIENTE
// u es la posicion horizontal de 0 a 1.
// v es la posicion vertical de 0 a 1.
__device__ Pixel effectGradient(float u, float v)
{
    return makeColor(
        u,
        v,
        2.0f - u
    );
}

// EFECTO 1: TABLERO DE AJEDREZ
// Multiplicar u y v por 8 divide la casilla en ocho zonas por eje.
// Prueba 4.0f, 16.0f o 32.0f.
__device__ Pixel effectCheckerboard(float u, float v)
{
    int x = static_cast<int>(u * 18.0f);
    int y = static_cast<int>(v * 18.0f);

    bool white = ((x + y) % 2) == 0;

    if (white)
    {
        return makeColor(0.95f, 0.95f, 0.95f);
    }

    return makeColor(0.08f, 0.08f, 0.12f);
}

// EFECTO 2: EJES DE COORDENADAS
// Dibuja una linea vertical y otra horizontal en el centro.
// El valor 0.01f controla el grosor.
__device__ Pixel effectCoordinates(float u, float v)
{
    float centerLineX =
        fabsf(u - 0.5f) < 0.01f
        ? 1.0f
        : 0.0f;

    float centerLineY =
        fabsf(v - 0.5f) < 0.01f
        ? 1.0f
        : 0.0f;

    return makeColor(
        centerLineX,
        centerLineY,
        0.25f + 0.75f * u * v
    );
}

// EFECTO 3: DISTANCIA AL CENTRO
// Calcula d = sqrt(x*x + y*y).
// Los puntos con igual distancia reciben colores similares.
__device__ Pixel effectDistance(float u, float v)
{
    float x = u - 0.5f;
    float y = v - 0.5f;

    float distance =
        sqrtf(x * x + y * y);

    return makeColor(
        distance * 2.0f,
        0.2f,
        1.0f - distance * 1.8f
    );
}

// EFECTO 4: ONDAS SENOIDALES
// Combina una onda horizontal con otra que la deforma verticalmente.
__device__ Pixel effectSineWaves(float u, float v)
{
    float wave =
        0.5f +
        0.5f *
        sinf(
            u * 12.0f * PI +
            sinf(v * 4.0f * PI)
        );

    return makeColor(
        wave,
        0.25f + 0.75f * (1.0f - wave),
        v
    );
}

// EFECTO 5: CIRCULOS CONCENTRICOS
// La distancia al centro entra en una funcion seno.
// Cambia 160.0f por 40.0f, 80.0f o 320.0f.
__device__ Pixel effectConcentricCircles(float u, float v)
{
    float x = u - 0.5f;
    float y = v - 0.5f;

    float distance =
        sqrtf(x * x + y * y);

    float rings =
        0.5f +
        0.5f *
        sinf(distance * 160.0f);

    return makeColor(
        rings,
        rings * 0.4f,
        1.0f - rings
    );
}

// EFECTO 6: ESPIRAL
// Combina el angulo alrededor del centro con la distancia.
// Cambia 8.0f para los brazos y 70.0f para las vueltas.
__device__ Pixel effectSpiral(float u, float v)
{
    float x = u - 0.5f;
    float y = v - 0.5f;

    float distance =
        sqrtf(x * x + y * y);

    float angle =
        atan2f(y, x);

    float spiral =
        0.5f +
        0.5f *
        sinf(
            angle * 8.0f +
            distance * 70.0f
        );

    return makeColor(
        spiral,
        0.2f + 0.8f * distance,
        1.0f - spiral
    );
}

// EFECTO 7: RUIDO
// Cada pixel usa sus coordenadas enteras para obtener un valor pseudoaleatorio.
__device__ Pixel effectNoise(float u, float v, int localX, int localY)
{
    float noise =
        pseudoRandom(localX, localY);

    return makeColor(
        noise,
        noise * noise,
        1.0f - noise
    );
}

// EFECTO 8: PLASMA
// Suma tres ondas con frecuencias y direcciones distintas.
__device__ Pixel effectPlasma(float u, float v)
{
    float value1 =
        sinf(u * 10.0f * PI);

    float value2 =
        sinf(v * 8.0f * PI);

    float value3 =
        sinf((u + v) * 6.0f * PI);

    float value =
        (value1 + value2 + value3) / 3.0f;

    value =
        0.5f +
        0.5f * value;

    return makeColor(
        value,
        0.5f + 0.5f * sinf(value * PI * 2.0f),
        1.0f - value
    );
}

// EFECTO 9: FRACTAL DE JULIA
// Cada pixel representa un numero complejo z.
// Se repite z = z*z + c hasta escapar o alcanzar el limite.
// cx y cy cambian por completo la forma del fractal.
__device__ Pixel effectJulia(float u, float v)
{
    float zx =
        (u - 0.5f) * 3.0f;

    float zy =
        (v - 0.5f) * 3.0f;

    const float cx = -0.8f;
    const float cy = 0.156f;

    int iteration = 0;
    constexpr int MAX_ITERATIONS = 120;

    while (
        zx * zx + zy * zy < 4.0f &&
        iteration < MAX_ITERATIONS)
    {
        float newX =
            zx * zx -
            zy * zy +
            cx;

        zy =
            2.0f * zx * zy +
            cy;

        zx = newX;

        ++iteration;
    }

    if (iteration == MAX_ITERATIONS)
    {
        return makeColor(0.0f, 0.0f, 0.0f);
    }

    float t =
        static_cast<float>(iteration) /
        static_cast<float>(MAX_ITERATIONS);

    return makeColor(
        9.0f * (1.0f - t) * t * t * t,
        15.0f * (1.0f - t) * (1.0f - t) * t * t,
        8.5f * (1.0f - t) * (1.0f - t) * (1.0f - t) * t
    );
}

// EFECTO 10: CONJUNTO DE MANDELBROT
// z empieza en cero y cada pixel representa el valor complejo c.
// Se repite z = z*z + c.
__device__ Pixel effectMandelbrot(float u, float v)
{
    float cx =
        (u - 0.5f) * 3.5f - 0.5f;

    float cy =
        (v - 0.5f) * 2.5f;

    float zx = 0.0f;
    float zy = 0.0f;

    int iteration = 0;
    constexpr int MAX_ITERATIONS = 140;

    while (
        zx * zx + zy * zy < 4.0f &&
        iteration < MAX_ITERATIONS)
    {
        float newX =
            zx * zx -
            zy * zy +
            cx;

        zy =
            2.0f * zx * zy +
            cy;

        zx = newX;

        ++iteration;
    }

    if (iteration == MAX_ITERATIONS)
    {
        return makeColor(0.0f, 0.0f, 0.0f);
    }

    float t =
        static_cast<float>(iteration) /
        static_cast<float>(MAX_ITERATIONS);

    return makeColor(
        t * 4.0f,
        t * t * 6.0f,
        1.0f - t
    );
}

// EFECTO 11: MAPA DE CALOR
// expf produce una caida suave desde el centro.
// Cambia 18.0f para concentrar o extender el calor.
__device__ Pixel effectHeatMap(float u, float v)
{
    float x = u - 0.5f;
    float y = v - 0.5f;

    float distance =
        sqrtf(x * x + y * y);

    float heat =
        expf(-distance * distance * 18.0f);

    return makeColor(
        heat * 1.5f,
        heat * heat,
        0.15f + 0.35f * (1.0f - heat)
    );
}

// EFECTO 12: CUADRICULA
// fmodf crea repeticion periodica.
// El valor 0.46f controla el grosor de las lineas.
__device__ Pixel effectGrid(float u, float v)
{
    float gridX =
        fabsf(
            fmodf(u * 16.0f, 1.0f) -
            0.5f
        );

    float gridY =
        fabsf(
            fmodf(v * 16.0f, 1.0f) -
            0.5f
        );

    float line =
        gridX > 0.46f ||
        gridY > 0.46f
        ? 1.0f
        : 0.0f;

    return makeColor(
        0.05f + line * 0.1f,
        0.1f + line * 0.8f,
        0.15f + line * 0.5f
    );
}

// EFECTO 13: RADAR
// sweepAngle controla la direccion del haz.
// El valor 12.0f controla lo estrecho que es.
__device__ Pixel effectRadar(float u, float v)
{
    float x = u - 0.5f;
    float y = v - 0.5f;

    float distance =
        sqrtf(x * x + y * y);

    float angle =
        atan2f(y, x);

    float sweepAngle = -0.7f;

    float angleDifference =
        fabsf(atan2f(
            sinf(angle - sweepAngle),
            cosf(angle - sweepAngle)
        ));

    float sweep =
        expf(-angleDifference * 12.0f);

    float rings =
        0.5f +
        0.5f *
        sinf(distance * 90.0f);

    float green =
        sweep * 0.9f +
        rings * 0.2f;

    if (distance > 0.48f)
    {
        green *= 0.1f;
    }

    return makeColor(
        0.0f,
        green,
        green * 0.18f
    );
}

// EFECTO 14: ESFERA ILUMINADA
// Reconstruye z para una esfera de radio 1.
// Usa un producto escalar para calcular iluminacion difusa.
__device__ Pixel effectSphere(float u, float v)
{
    float x =
        (u - 0.5f) * 2.0f;

    float y =
        (v - 0.5f) * 2.0f;

    float radiusSquared =
        x * x + y * y;

    if (radiusSquared > 1.0f)
    {
        return makeColor(
            0.02f,
            0.03f,
            0.08f
        );
    }

    float z =
        sqrtf(1.0f - radiusSquared);

    float lightX = -0.4f;
    float lightY = -0.5f;
    float lightZ = 0.8f;

    float lightLength =
        sqrtf(
            lightX * lightX +
            lightY * lightY +
            lightZ * lightZ
        );

    lightX /= lightLength;
    lightY /= lightLength;
    lightZ /= lightLength;

    float diffuse =
        fmaxf(
            x * lightX +
            y * lightY +
            z * lightZ,
            0.0f
        );

    float highlight =
        powf(diffuse, 24.0f);

    return makeColor(
        0.12f + diffuse * 0.25f + highlight,
        0.18f + diffuse * 0.5f + highlight,
        0.4f + diffuse * 0.55f + highlight
    );
}

// EFECTO 15: INTERFERENCIA
// Dos fuentes emiten ondas circulares.
// Al sumarlas aparecen refuerzos y cancelaciones.
__device__ Pixel effectInterference(float u, float v)
{
    float x1 = u - 0.32f;
    float y1 = v - 0.5f;

    float x2 = u - 0.68f;
    float y2 = v - 0.5f;

    float distance1 =
        sqrtf(x1 * x1 + y1 * y1);

    float distance2 =
        sqrtf(x2 * x2 + y2 * y2);

    float wave =
        sinf(distance1 * 90.0f) +
        sinf(distance2 * 90.0f);

    wave =
        0.5f +
        0.25f * wave;

    return makeColor(
        wave,
        0.2f + wave * 0.5f,
        1.0f - wave
    );
}

// EFECTO EXTRA
// Esta funcion no se usa actualmente en el switch.
// Puedes asignarla a una casilla para experimentar.
__device__ Pixel effectFinal(float u, float v)
{
    float x = u - 0.5f;
    float y = v - 0.5f;

    float distance =
        sqrtf(x * x + y * y);

    float angle =
        atan2f(y, x);

    float value =
        sinf(angle * 12.0f) *
        cosf(distance * 70.0f);

    value =
        0.5f +
        0.5f * value;

    float glow =
        expf(-distance * 4.0f);

    return makeColor(
        value * glow * 2.0f,
        (1.0f - value) * glow * 1.5f,
        0.3f + value * 0.7f
    );
}

// KERNEL PRINCIPAL
// __global__ significa que se lanza desde la CPU y se ejecuta en la GPU.
// Cada hilo calcula exactamente un pixel.
__global__ void pixelLabKernel(
    Pixel* image,
    int width,
    int height)
{
    // Coordenada X global del hilo.
    int x =
        blockIdx.x * blockDim.x +
        threadIdx.x;

    // Coordenada Y global del hilo.
    int y =
        blockIdx.y * blockDim.y +
        threadIdx.y;

    if (x >= width || y >= height)
    {
        return;
    }

    int tileColumn =
        x / TILE_WIDTH;

    int tileRow =
        y / TILE_HEIGHT;

    int tileIndex =
        tileRow * GRID_COLUMNS +
        tileColumn;

    int localX =
        x % TILE_WIDTH;

    int localY =
        y % TILE_HEIGHT;

    float u =
        static_cast<float>(localX) /
        static_cast<float>(TILE_WIDTH - 1);

    float v =
        static_cast<float>(localY) /
        static_cast<float>(TILE_HEIGHT - 1);

    Pixel color;

    // Selecciona el efecto segun la casilla, de 0 a 15.
    switch (tileIndex)
    {
    case 0:
        color = effectGradient(u, v);
        break;

    case 1:
        color = effectCheckerboard(u, v);
        break;

    case 2:
        color = effectCoordinates(u, v);
        break;

    case 3:
        color = effectDistance(u, v);
        break;

    case 4:
        color = effectSineWaves(u, v);
        break;

    case 5:
        color = effectConcentricCircles(u, v);
        break;

    case 6:
        color = effectSpiral(u, v);
        break;

    case 7:
        color = effectNoise(u, v, localX, localY);
        break;

    case 8:
        color = effectPlasma(u, v);
        break;

    case 9:
        color = effectJulia(u, v);
        break;

    case 10:
        color = effectMandelbrot(u, v);
        break;

    case 11:
        color = effectHeatMap(u, v);
        break;

    case 12:
        color = effectGrid(u, v);
        break;

    case 13:
        color = effectRadar(u, v);
        break;

    case 14:
        color = effectSphere(u, v);
        break;

    default:
        color = effectInterference(u, v);
        break;
    }

    // Bordes entre las casillas.
    bool border =
        localX < 3 ||
        localY < 3 ||
        localX >= TILE_WIDTH - 3 ||
        localY >= TILE_HEIGHT - 3;

    if (border)
    {
        color = makeColor(
            0.95f,
            0.95f,
            1.0f
        );
    }

    image[y * width + x] = color;
}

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

// Guarda la imagen en formato BMP de 24 bits.
// Esta funcion se ejecuta en la CPU.
bool saveBMP(
    const char* filename,
    const Pixel* image,
    int width,
    int height)
{
    FILE* file = nullptr;

    if (
        fopen_s(
            &file,
            filename,
            "wb"
        ) != 0 ||
        file == nullptr)
    {
        std::fprintf(
            stderr,
            "No se pudo crear %s\n",
            filename
        );

        return false;
    }

    int rowSize =
        ((width * 3 + 3) / 4) * 4;

    int padding =
        rowSize - width * 3;

    BMPFileHeader fileHeader;
    BMPInfoHeader infoHeader;

    infoHeader.width = width;
    infoHeader.height = height;
    infoHeader.imageSize =
        rowSize * height;

    fileHeader.fileSize =
        fileHeader.pixelOffset +
        infoHeader.imageSize;

    std::fwrite(
        &fileHeader,
        sizeof(fileHeader),
        1,
        file
    );

    std::fwrite(
        &infoHeader,
        sizeof(infoHeader),
        1,
        file
    );

    unsigned char paddingBytes[3] =
    { 0, 0, 0 };

    for (int y = height - 1; y >= 0; --y)
    {
        const Pixel* row =
            image + y * width;

        std::fwrite(
            row,
            sizeof(Pixel),
            width,
            file
        );

        if (padding > 0)
        {
            std::fwrite(
                paddingBytes,
                1,
                padding,
                file
            );
        }
    }

    std::fclose(file);

    return true;
}

// PUNTO DE ENTRADA DEL PROGRAMA
// 1. Reserva memoria en CPU.
// 2. Reserva memoria en GPU.
// 3. Lanza el kernel.
// 4. Copia la imagen a la CPU.
// 5. Guarda el BMP.
// 6. Libera la memoria.
int main()
{
    std::printf(
        "CUDA Playground\n"
    );

    std::printf(
        "Generando laboratorio visual de %d x %d...\n",
        WIDTH,
        HEIGHT
    );

    std::size_t imageSize =
        static_cast<std::size_t>(WIDTH) *
        static_cast<std::size_t>(HEIGHT) *
        sizeof(Pixel);

    Pixel* hostImage =
        static_cast<Pixel*>(
            std::malloc(imageSize)
            );

    if (hostImage == nullptr)
    {
        std::fprintf(
            stderr,
            "No se pudo reservar memoria en la CPU.\n"
        );

        return 1;
    }

    Pixel* deviceImage = nullptr;

    cudaError_t error =
        cudaMalloc(
            reinterpret_cast<void**>(
                &deviceImage
                ),
            imageSize
        );

    if (error != cudaSuccess)
    {
        std::fprintf(
            stderr,
            "cudaMalloc fallo: %s\n",
            cudaGetErrorString(error)
        );

        std::free(hostImage);

        return 1;
    }

    // Cada bloque contiene 16 x 16 = 256 hilos.
    dim3 threadsPerBlock(16, 16);

    dim3 blocksPerGrid(
        (
            WIDTH +
            threadsPerBlock.x -
            1
            ) /
        threadsPerBlock.x,

        (
            HEIGHT +
            threadsPerBlock.y -
            1
            ) /
        threadsPerBlock.y
    );

    pixelLabKernel << <
        blocksPerGrid,
        threadsPerBlock
        >> > (
            deviceImage,
            WIDTH,
            HEIGHT
            );

    error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        std::fprintf(
            stderr,
            "Error lanzando el kernel: %s\n",
            cudaGetErrorString(error)
        );

        cudaFree(deviceImage);
        std::free(hostImage);

        return 1;
    }

    // Espera a que la GPU termine y detecta errores de ejecucion.
    error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
    {
        std::fprintf(
            stderr,
            "Error ejecutando el kernel: %s\n",
            cudaGetErrorString(error)
        );

        cudaFree(deviceImage);
        std::free(hostImage);

        return 1;
    }

    error = cudaMemcpy(
        hostImage,
        deviceImage,
        imageSize,
        cudaMemcpyDeviceToHost
    );

    if (error != cudaSuccess)
    {
        std::fprintf(
            stderr,
            "cudaMemcpy fallo: %s\n",
            cudaGetErrorString(error)
        );

        cudaFree(deviceImage);
        std::free(hostImage);

        return 1;
    }

    const char* filename =
        "cuda_playground.bmp";

    if (
        !saveBMP(
            filename,
            hostImage,
            WIDTH,
            HEIGHT
        ))
    {
        cudaFree(deviceImage);
        std::free(hostImage);

        return 1;
    }

    cudaFree(deviceImage);
    std::free(hostImage);

    std::printf(
        "\nImagen creada correctamente:\n%s\n",
        filename
    );

    return 0;
}
