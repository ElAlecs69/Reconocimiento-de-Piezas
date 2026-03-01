% Paso 1: Leer y binarizar la imagen
A = imread('piezas1.jpg');
if size(A, 3) == 3
    A = rgb2gray(A);  % Convertir a escala de grises si es necesario
end
BW = imbinarize(A);   % Binarizar
%BW = imcomplement(BW); % Fondo negro, piezas blancas (opcional según imagen)
BW = bwareaopen(BW, 43); % Eliminar ruido pequeño

% Paso 2: Etiquetar componentes conectados
[L, num] = bwlabel(BW);

fprintf('Total de piezas detectadas: %d\n', num);

% Paso 3: Calcular momentos de Hu para cada componente
huTable = zeros(num, 7); % Guardar momentos de Hu

for k = 1:num
    pieza = (L == k);  % Máscara de la pieza
    stats = regionprops(pieza, 'Centroid', 'BoundingBox');
    
    % Obtener momentos geométricos
    m = regionprops(pieza, 'Image');
    hu = computeHuMoments(m.Image);  % Calcular momentos Hu
    huTable(k, :) = hu;
    
    % Visualizar en la imagen
    figure(1), imshow(BW); hold on;
    c = stats.Centroid;
    rectangle('Position', stats.BoundingBox, 'EdgeColor', 'r');
    text(c(1), c(2), sprintf('%d', k), 'Color', 'y', 'FontSize', 12);
end

% Paso 4: Clasificación básica (puedes definir tus propias reglas)
% Por ejemplo, agrupando por similitud de momentos (clustering)
% o comparando con una base conocida

disp("Momentos invariantes de Hu de cada pieza:");
disp(huTable);

% Función auxiliar para calcular momentos de Hu
function hu = computeHuMoments(img)
    img = double(img);
    stats = regionprops(img, 'Image');
    if ~isempty(stats)
        m = moments(stats.Image);
        hu = humoments(m);
    else
        hu = zeros(1, 7);
    end
end

% Función para calcular momentos geométricos
function m = moments(img)
    m00 = sum(img(:));
    [X, Y] = meshgrid(1:size(img, 2), 1:size(img, 1));
    m10 = sum(sum(X .* img));
    m01 = sum(sum(Y .* img));
    x_bar = m10 / m00;
    y_bar = m01 / m00;
    
    % Momentos centrales
    m20 = sum(sum((X - x_bar).^2 .* img));
    m02 = sum(sum((Y - y_bar).^2 .* img));
    m11 = sum(sum((X - x_bar).*(Y - y_bar) .* img));
    m30 = sum(sum((X - x_bar).^3 .* img));
    m03 = sum(sum((Y - y_bar).^3 .* img));
    m21 = sum(sum((X - x_bar).^2 .* (Y - y_bar) .* img));
    m12 = sum(sum((X - x_bar) .* (Y - y_bar).^2 .* img));
    
    m = [m00 m10 m01 m20 m02 m11 m30 m03 m21 m12];
end

% Función para calcular los 7 momentos invariantes de Hu
function hu = humoments(m)
    % Normalización
    eta20 = m(4) / m(1)^2;
    eta02 = m(5) / m(1)^2;
    eta11 = m(6) / m(1)^2;
    eta30 = m(7) / m(1)^(2.5);
    eta03 = m(8) / m(1)^(2.5);
    eta21 = m(9) / m(1)^(2.5);
    eta12 = m(10) / m(1)^(2.5);
    
    % Momentos de Hu
    hu(1) = eta20 + eta02;
    hu(2) = (eta20 - eta02)^2 + 4*eta11^2;
    hu(3) = (eta30 - 3*eta12)^2 + (3*eta21 - eta03)^2;
    hu(4) = (eta30 + eta12)^2 + (eta21 + eta03)^2;
    hu(5) = (eta30 - 3*eta12)*(eta30 + eta12)*((eta30 + eta12)^2 - 3*(eta21 + eta03)^2) + ...
            (3*eta21 - eta03)*(eta21 + eta03)*(3*(eta30 + eta12)^2 - (eta21 + eta03)^2);
    hu(6) = (eta20 - eta02)*((eta30 + eta12)^2 - (eta21 + eta03)^2) + ...
            4*eta11*(eta30 + eta12)*(eta21 + eta03);
    hu(7) = (3*eta21 - eta03)*(eta30 + eta12)*((eta30 + eta12)^2 - 3*(eta21 + eta03)^2) - ...
            (eta30 - 3*eta12)*(eta21 + eta03)*(3*(eta30 + eta12)^2 - (eta21 + eta03)^2);
end
