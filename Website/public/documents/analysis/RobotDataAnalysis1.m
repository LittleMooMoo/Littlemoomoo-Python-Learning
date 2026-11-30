%% State-estimation data analysis script;

clc;
clear;
load("robotdata.mat");
plot_vels = 0;
% I didn't know there are so many plots to plot at first, so I had to plot
% and export the graphic one by one here, and these are straight forward
% codes, so not too much comment here;
if plot_vels == 1
    %% Plot the filtered vel together
    hold on;
    plot(data.time_s, data.filtered_body_velocity_world_x_m_s, ...
    '-', 'Color', 'red', 'LineWidth', 1.5);
    
    plot(data.time_s, data.filtered_body_velocity_world_y_m_s, ...
    '-', 'Color', 'green', 'LineWidth', 1.5);
    
    plot(data.time_s, data.filtered_body_velocity_world_z_m_s, ...
    '-', 'Color', 'yellow', 'LineWidth', 1.5);
    title("Filtered Body Velocity vs Time");
    xlabel("Time [sec]");
    ylabel("Filtered body velocity [m/s]");
    grid on;
    legend("filtered body vel x", "filtered body vel y", ...
    "filtered body vel z");
    hold off;
    
    %% Plot integrated vel together
    figure;
    plot(data.time_s,data.integrated_velocity_world_x_m_s,'red', ...
    'LineWidth',1.5);
    hold on;
    plot(data.time_s,data.integrated_velocity_world_y_m_s,'green', ...
    'LineWidth',1.5);
    hold on;
    plot(data.time_s,data.integrated_velocity_world_z_m_s,'yellow', ...
    'LineWidth',1.5);
    
    title("Integrated Body Velocity vs Time");
    xlabel("Time [sec]");
    ylabel("Integrated body velocity [m/s]");
    grid on;
    legend("integrated body vel x","integrated body vel y",...
    "integrated body vel z");
    hold off;
    
    %% Plot the foot velocity together;
    figure;
    plot(data.time_s,data.foot_velocity_estimate_world_x_m_s,'red', ...
    'LineWidth',1.5');
    hold on;
    plot(data.time_s,data.foot_velocity_estimate_world_y_m_s,'green', ...
    'LineWidth',1.5);
    hold on;
    plot(data.time_s,data.foot_velocity_estimate_world_z_m_s,'yellow', ...
    'LineWidth',1.5);
    title("Measured Foot Velocity vs Time");
    xlabel("Time [sec]");
    ylabel("Estimated velocity [m/s]");
    grid on;
    legend("measured foot vel x","measured foot vel y",...
    "measured foot vel z");
    
    hold off;
    
    %% Plot the filtered velocity separately in components
    
    figure;
    plot(data.time_s, data.filtered_body_velocity_world_x_m_s, ...
    '-', 'Color', 'red', 'LineWidth', 1.5);
    title("Filtered Body Velocity X vs Time");
    xlabel("Time [sec]");
    ylabel("Filtered body velocity X [m/s]");
    grid on;
    
    figure;
    plot(data.time_s, data.filtered_body_velocity_world_y_m_s, ...
    '-', 'Color', 'green', 'LineWidth', 1.5);
    title("Filtered Body Velocity Y vs Time");
    xlabel("Time [sec]");
    ylabel("Filtered body velocity Y [m/s]");
    grid on;
    figure;
    plot(data.time_s, data.filtered_body_velocity_world_z_m_s, ...
    '-', 'Color', 'yellow', 'LineWidth', 1.5);
    title("Filtered Body Velocity Z vs Time");
    xlabel("Time [sec]");
    ylabel("Filtered body velocity Z [m/s]");
    grid on;
    
    %% Plot the integrated velocity seperately;
    figure;
    plot(data.time_s,data.integrated_velocity_world_x_m_s,'red', ...
    'LineWidth',1.5);
    title("Integrated Velocity X vs Time");
    xlabel("Time [sec]");
    ylabel("Estimated velocity X [m/s]");
    grid on;
    
    figure;
    plot(data.time_s,data.integrated_velocity_world_y_m_s,'green', ...
    'LineWidth',1.5);
    title("Integrated Velocity Y vs Time");
    xlabel("Time [sec]");
    ylabel("Estimated velocity Y [m/s]");
    grid on;
    
    figure;
    plot(data.time_s,data.integrated_velocity_world_z_m_s,'yellow', ...
    'LineWidth',1.5);
    title("Integrated Velocity Z vs Time");
    xlabel("Time [sec]");
    ylabel("Estimated velocity Z [m/s]");
    grid on;
    
    %% Plot the foot velocity separately
    figure;
    plot(data.time_s,data.foot_velocity_estimate_world_x_m_s,'red', ...
    'LineWidth',1.5');
    title("Measured Foot Velocity X vs Time");
    xlabel("Time [sec]");
    ylabel("Estimated velocity X [m/s]");
    grid on;
    
    figure;
    plot(data.time_s,data.foot_velocity_estimate_world_y_m_s,'green', ...
    'LineWidth',1.5);
    title("Measured Foot Velocity Y vs Time");
    xlabel("Time [sec]");
    ylabel("Estimated velocity Y [m/s]");
    grid on;
    
    figure;
    plot(data.time_s,data.foot_velocity_estimate_world_z_m_s,'yellow', ...
    'LineWidth',1.5);
    title("Measured Foot Velocity Z vs Time");
    xlabel("Time [sec]");
    ylabel("Estimated velocity Z [m/s]");
    grid on;
end

%% plots and exports acceleration

% In the following, I had to automate plotting and exporting, so I wrote
% the very classic program I loved: using automated flag-switching 
% to plot and export, and using struct and name list for title, member
% selection and legends;

% To show the robot's motion, it is also useful to plot the body's euler
% angles, gyro, and linear acceleration measured/filtered.
% this field list is for dynamic struct member accessing;
selected_fields = {'body_quaternion_world_w',...
    'body_quaternion_world_x','body_quaternion_world_y',...
    'body_quaternion_world_z',...
    'body_gyro_x_rad_s','body_gyro_y_rad_s','body_gyro_z_rad_s',...
    'measured_acceleration_world_x_m_s2',...
    'measured_acceleration_world_y_m_s2',...
    'measured_acceleration_world_z_m_s2',...
    'filtered_body_acceleration_world_x_m_s2',...
    'filtered_body_acceleration_world_y_m_s2',...
    'filtered_body_acceleration_world_z_m_s2'};

% Readable names and units in the same order as selected_fields.
% The plot unit is added by AI for better clarity;
plot_names = {'Body Quaternion W','Body Quaternion X',...
    'Body Quaternion Y','Body Quaternion Z',...
    'Body Gyro X','Body Gyro Y','Body Gyro Z',...
    'Measured Acceleration X','Measured Acceleration Y',...
    'Measured Acceleration Z',...
    'Filtered Acceleration X','Filtered Acceleration Y',...
    'Filtered Acceleration Z'};
plot_units = {'unitless','unitless','unitless','unitless',...
    'rad/s','rad/s','rad/s',...
    'm/s^2','m/s^2','m/s^2','m/s^2','m/s^2','m/s^2'};

% put all the selected members into a cell array for automated plotting;
body_data = cell(1,length(selected_fields));
% 5 flags because I have 5 for loops;
flags =  zeros(5,1);

% this for loop parse dynamic struct memebrs into the cell array;
for i = 1:length(selected_fields)
    body_data{i} = data.(selected_fields{i});
end
% declare a color list for plot colors, and initialize its index;
color = ["red","green","yellow"];
j = 1;

% this long for loop is used to switch the flag on and off, after the first
% selection, it will also turn the previous flag off so don't plot
% repeatedly;
for k = 1: 5
    flags(k) = 1;
    if i ~=1
    flags(1:k-1) = 0;
    end
% this is an example: once this flag turns on, it will execute the
% following
if flags(1) ==1
    % this for loop plots across all the selected fields, so it basically
    % plots all the components vs time, with no "hold on"
    for i = 1:length(selected_fields)
        if j > 3
            j = 1;
        end
        fig = figure;
        plot(data.time_s,body_data{i},color(j),'LineWidth',1.5);
        title(sprintf("%s vs Time",plot_names{i}));
        xlabel("Time [sec]");
        ylabel(sprintf("%s [%s]",plot_names{i},plot_units{i}));
        grid on;
        current_plot = gca;
        exportgraphics(current_plot,sprintf("%s.png",selected_fields{i}));
        close(fig);
        j = j+1;
    end
end

if flags(2) ==1
Color1 = ["white",color];
fig = figure;
j =1;
for i = 1:4
    % this for loop plots the quaternions in one plot;
    hold on;
    plot(data.time_s,body_data{i},Color1(j),'LineWidth',1.5);
    title("Body Quaternion vs Time");
    xlabel("Time [sec]");
    ylabel("Quaternion Value");
    grid on;
    j = j+1;
end
legend(plot_names(1:4));
% after plotting, get the handle of the current axes of the current figure,
% then parse that handle to export the graphic;
current_plot = gca;
exportgraphics(current_plot,"Body Quaternion vs Time.png");
close(fig);
hold off;
end

if flags(3) ==1
fig = figure;
j =1;
for i = 5:7
    hold on;
    % plots all angular velocity in one plot;
    plot(data.time_s,body_data{i},color(j),'LineWidth',1.5);
    title("Body Gyro vs Time");
    xlabel("Time [sec]");
    ylabel("Body Gyro [rad/s]");
    grid on;
    j = j+1;
end
legend(plot_names(5:7));
current_plot = gca;
exportgraphics(current_plot,"Body Gyro vs Time.png");
close(fig);
hold off;
end

j =1;
if flags(4) ==1
    fig = figure;
    for i = 8:10
        hold on;
        % plots the acceleration measurement
        plot(data.time_s,body_data{i},color(j),'LineWidth',1.5);
        title("Measured Acceleration vs Time");
        xlabel("Time [sec]");
        ylabel("Measured Acceleration [m/s^2]");
        grid on;
        j = j+1;
    end
    legend(plot_names(8:10));
    current_plot = gca;
    exportgraphics(current_plot,"Measured Acceleration vs Time.png");
    close(fig);
    hold off;
end

j =1;
if flags(5) ==1
    fig = figure;
    for i = 11:13
        hold on;
        % plots the filtered acceleration;
        plot(data.time_s,body_data{i},color(j),'LineWidth',1.5);
        title("Filtered Acceleration vs Time");
        xlabel("Time [sec]");
        ylabel("Filtered Acceleration [m/s^2]");
        grid on;
        j = j+1;
    end
    legend(plot_names(11:13));
    current_plot = gca;
    exportgraphics(current_plot,"Filtered Acceleration vs Time.png");
    close(fig);
    hold off;
end
end
