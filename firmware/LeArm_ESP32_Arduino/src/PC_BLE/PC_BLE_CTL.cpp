#include "PC_BLE_CTL.hpp"
#include "string.h"
#include <Wire.h>
#include "./../../Config.h"

#define SERIAL_PC_BLE Serial

uint8_t rx_dma_buf[128];
uint8_t rx_fifo[256];

uint8_t PC_BLE_CTL::transmit_data(const uint8_t* pdata, uint16_t size)
{
  return (uint8_t)SERIAL_PC_BLE.write(pdata , size);
}

void PC_BLE_CTL::packet_transmit(uint8_t* data, uint8_t len)
{
  uint8_t send_data[128];
  send_data[0] = APP_PACKET_HEADER;
  send_data[1] = APP_PACKET_HEADER;
  send_data[2] = len+1;
  for(int i = 0 ; i < len ; i++){
    send_data[i+3] = data[i];
  }
  transmit_data(send_data, len+3);
}


void PC_BLE_CTL::unpack(void)
{
  uint8_t data[MAX_PACKET_LENGTH];
  size_t readlen = 0;
  
  static uint8_t buffer_index = 0;
  uint8_t rec = 0;
  while (SERIAL_PC_BLE.available() > 0) 
  {
    rec = SERIAL_PC_BLE.read();
    switch(packet_status)
    {
      case PACKET_HEADER_1:
        packet_status = rec == APP_PACKET_HEADER ? PACKET_HEADER_2: PACKET_HEADER_1;
        tmp_packet.packet_header[0] = rec;
        break;

      case PACKET_HEADER_2:
        packet_status = rec == APP_PACKET_HEADER ? PACKET_DATA_LENGTH: PACKET_HEADER_1;
        tmp_packet.packet_header[1] = rec;
        break;

      case PACKET_DATA_LENGTH:
        packet_status = rec != 0 ? PACKET_FUNCTION: PACKET_HEADER_1;
        tmp_packet.data_len = rec;
        break;

      case PACKET_FUNCTION:
        packet_status = rec < APP_FUNC_NULL ? PACKET_DATA : PACKET_HEADER_1;
        tmp_packet.cmd = rec;
        if(tmp_packet.data_len == 2)
        {
          memcpy(&packet , &tmp_packet , sizeof(PacketObjectTypeDef));
          unpack_successful = true;
          packet_status = PACKET_HEADER_1;
        }
        buffer_index = 0;
        break;

      case PACKET_DATA:
        tmp_packet.buffer[buffer_index] = rec;
        buffer_index++;
        if(buffer_index >= tmp_packet.data_len - 2)
        {
          memcpy(&packet , &tmp_packet , sizeof(PacketObjectTypeDef));
          unpack_successful = true;
          packet_status = PACKET_HEADER_1;
        }
        break;

      default:
        packet_status = PACKET_HEADER_1;
        break;
    }
    if(unpack_successful)
    {
      return;
    }
  }
}

/* ---- On-board motion ------------------------------------------ */

void PC_BLE_CTL::ensure_cur(LeArm_t* robot)
{
  if(cur_valid) return;
  for(uint8_t i = 0; i < 6; i++)
  {
    int p = robot->knot_read(i + 1);
    cur[i] = (p >= 0 && p <= 1000) ? p : 500;
  }
  cur_valid = true;
}

void PC_BLE_CTL::send_cur(LeArm_t* robot)
{
  for(uint8_t i = 0; i < 6; i++)
    robot->knot_run(i + 1, (int)(cur[i] + 0.5f), MOTION_TICK_MS + 10);
}

/* Called every loop: advances the trajectory or velocity command every MOTION_TICK_MS. */
void PC_BLE_CTL::motion_tick(LeArm_t* robot)
{
  uint32_t now = millis();
  if(now - last_tick < MOTION_TICK_MS) return;
  uint32_t dt = now - last_tick;
  last_tick = now;

  if(traj_active)
  {
    uint32_t t = now - traj_start_ms;
    if(t >= traj_t[traj_n - 1])
    {
      for(uint8_t j = 0; j < 6; j++) cur[j] = traj_p[traj_n - 1][j];
      traj_active = false;
    }
    else
    {
      uint16_t k = 0;
      while(k + 2 < traj_n && traj_t[k + 1] <= t) k++;
      float u = (float)(t - traj_t[k]) / (float)(traj_t[k + 1] - traj_t[k]);
      uint16_t a = k > 0 ? k - 1 : 0, d = (k + 2 < traj_n) ? k + 2 : traj_n - 1;
      for(uint8_t j = 0; j < 6; j++)
      {
        /* Catmull-Rom through the waypoints: smooth, passes through every point */
        float p0 = traj_p[a][j], p1 = traj_p[k][j], p2 = traj_p[k + 1][j], p3 = traj_p[d][j];
        cur[j] = 0.5f * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                         + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u);
      }
    }
    send_cur(robot);
  }
  else if(now < vel_until)
  {
    for(uint8_t j = 0; j < 6; j++)
    {
      cur[j] += vel[j] * dt / 1000.0f;
      if(cur[j] < 0) cur[j] = 0;
      if(cur[j] > 1000) cur[j] = 1000;
    }
    send_cur(robot);
  }
}

void PC_BLE_CTL::init(int pc_ble_flag)
{
  cur_valid = false;
  traj_n = 0;
  traj_active = false;
  vel_until = 0;
  last_tick = 0;
  running_time = 200;
  unpack_successful = false;
  pinMode(IO_BLE_CTL, OUTPUT);
  /* Control whether Bluetooth is powered on (控制蓝牙是否上电)  */
  if(pc_ble_flag == 0) // PC control (PC控制)
  {
    digitalWrite(IO_BLE_CTL, LOW);
  }else{ // Bluetooth control (蓝牙控制)
    digitalWrite(IO_BLE_CTL, HIGH);
  }
  pose.x = 15;
  pose.y = 0;
  pose.z = 2;
  pose.pitch = -30;
  Wire.begin(IIC_SDA, IIC_SCL);   // the ultrasonic sensor's 4-pin port
  Wire.setTimeOut(20);
}

/* Hiwonder ultrasonic module: I2C address 0x77, distance in mm in registers 0 (low) and 1 (high).
   Takes about a millisecond and doesn't touch the servo bus, so it is safe while a trajectory runs. */
static uint16_t distance_mm()
{
  Wire.beginTransmission(0x77);
  Wire.write(0);
  if (Wire.endTransmission() != 0 || Wire.requestFrom(0x77, 2) != 2)
  {
    return 0xFFFF;
  }
  uint16_t lo = Wire.read();
  return lo | (Wire.read() << 8);
}

/* header header len cmd count time [id duty] */
void PC_BLE_CTL::PC_BLE_Task(LeArm_t* robot,Led_t* led,Buzzer_t* buzzer)
{
  motion_tick(robot);
  unpack();
  if(unpack_successful)
  {
    unpack_successful = false;
    if(packet.cmd == APP_ACTION_GROUP_RUN)
    {
      robot->action_group_reset();
    }
    status = (AppFunctionStatus)packet.cmd;
  }

  uint8_t send_data[30] = {0};
  
  switch (status)
  {
      case APP_VERSION_QUERY:{
        send_data[0] = APP_VERSION_QUERY;
        send_data[1] = SERVO_TYPE;
        send_data[2] = SOFTWARE_VERSION;
        delay(30);
        packet_transmit(send_data, 3);
        memset(send_data, 0, sizeof(send_data));
        status = APP_FUNC_NULL;
      }break;

      case APP_SERVO_OFFSET_READ:{
        send_data[0] = APP_SERVO_OFFSET_READ;
        for (uint8_t i = 0; i < 6; i++)
        {
          send_data[(2 * i) + 1] = 1 + i;
          send_data[(2 * i) + 2] = (uint8_t)robot->offset_read(1 + i);
        }
        delay(20);
        packet_transmit(send_data, 13);
        memset(send_data, 0, sizeof(send_data));
        status = APP_FUNC_NULL;
      }break;
  
      case APP_MULT_SERVO_MOVE:{
          servos_count = packet.buffer[0];
          servos_count = packet.buffer[0];
          running_time = MERGE_HL(packet.buffer[2], packet.buffer[1]);
          for (uint8_t i = 0; i < servos_count; i++)
          {
              set_id = packet.buffer[3 + i * 3];
              set_duty = MERGE_HL(packet.buffer[5 + i * 3], packet.buffer[4 + i * 3]);
              robot->knot_run(set_id, set_duty, running_time);
              if(set_id >= 1 && set_id <= 6) cur[set_id - 1] = set_duty;
              traj_active = false;
              vel_until = 0;
          }
          status = APP_FUNC_NULL;
      }break;

      case APP_COORDINATE_SET:{
          static uint32_t last_time = 0;
          float x = (int8_t)packet.buffer[0]/10.0f;
          float y = (int8_t)packet.buffer[1]/10.0f;
          float z = (int8_t)packet.buffer[2]/10.0f;
#if (SERVO_TYPE == TYPE_PWM_SERVO)
          if(robot->coordinate_set(pose.x+x , pose.y+y , pose.z+z , pose.pitch , -90 , 0 , 150))
#else
          if(robot->coordinate_set(pose.x+x , pose.y+y , pose.z+z , pose.pitch , -90 , 0 , 50))
#endif
          {
            pose.x += x;
            pose.y += y;
            pose.z += z;
          }else{
            if(last_time < millis()){
              last_time = millis() + 200;
              buzzer->blink(1000, 50, 150, 1);
            }
          }
          status = APP_FUNC_NULL;
      }break;

      case APP_ACTION_GROUP_RUN:{
          packet.action_group_index = packet.buffer[0];
          packet.running_times = MERGE_HL(packet.buffer[2], packet.buffer[1]);
          if(robot->action_group_run(packet.action_group_index, packet.running_times))
          {
            status = APP_FUNC_NULL;
          }
      }break;
          
      case APP_FULL_ACTION_STOP:{
          robot->action_group_stop();
          status = APP_FUNC_NULL;
      }break;
      
      case APP_FULL_ACTION_ERASE:{
          robot->action_group_erase();
          delay(5);
          uint8_t cmd[1] = {APP_FULL_ACTION_ERASE};
          packet_transmit(cmd, 1);
          status = APP_FUNC_NULL;
      }break;

      case APP_SERVO_OFFSET_SET:{
			  robot->offset_set(packet.buffer[0], (int8_t)packet.buffer[1]);
			  status = APP_FUNC_NULL;
      }break;

      case APP_SERVO_OFFSET_DOWNLOAD:{
        robot->offset_save();
        send_data[0] = APP_SERVO_OFFSET_DOWNLOAD;
        delay(20);
        packet_transmit(send_data , 1);
        status = APP_FUNC_NULL;
      }break;
      
      case APP_SERVOS_RESET:{
          robot->reset(1000);
          pose.x = DEFAULT_X;
          pose.y = DEFAULT_Y;
          pose.z = DEFAULT_Z;
          pose.pitch = -30;
          delay(5);
          status = APP_FUNC_NULL;
      }break;
      
      case APP_SERVOS_READ:{
        send_data[0] = APP_SERVOS_READ;
        for (uint8_t i = 0; i < 6; i++)
        {
          send_data[i*3+1] = 1 + i;
          uint16_t duty = robot->knot_read(1 + i);
          send_data[i*3+2] = duty&0xFF;
          send_data[i*3+3] = (duty>>8)&0xFF;
        }
        delay(10);
        packet_transmit(send_data, 19);
        memset(send_data, 0, sizeof(send_data));
        status = APP_FUNC_NULL;
      }break;
      
      case APP_SERVOS_TORQUE:{
        servos_count = packet.buffer[0];
        for (uint8_t i = 0; i < servos_count; i++)
        {
          robot->knot_torque(packet.buffer[1 + i * 2], packet.buffer[2 + i * 2] != 0);
        }
        status = APP_FUNC_NULL;
      }break;

      case APP_TRAJ_CLEAR:{
        ensure_cur(robot);
        traj_active = false;
        vel_until = 0;
        traj_n = 1;
        traj_t[0] = 0;
        for(uint8_t j = 0; j < 6; j++) traj_p[0][j] = (int16_t)(cur[j] + 0.5f);
        status = APP_FUNC_NULL;
      }break;

      case APP_TRAJ_APPEND:{
        uint8_t n = packet.buffer[0];
        for(uint8_t i = 0; i < n && traj_n < TRAJ_MAX_POINTS && traj_n > 0; i++)
        {
          uint8_t* b = packet.buffer + 1 + i * 14;
          uint16_t dt_ms = MERGE_HL(b[1], b[0]);
          traj_t[traj_n] = traj_t[traj_n - 1] + (dt_ms > 0 ? dt_ms : 1);
          for(uint8_t j = 0; j < 6; j++) traj_p[traj_n][j] = (int16_t)MERGE_HL(b[3 + 2 * j], b[2 + 2 * j]);
          traj_n++;
        }
        status = APP_FUNC_NULL;
      }break;

      case APP_TRAJ_START:{
        if(traj_n > 1)
        {
          traj_start_ms = millis();
          traj_active = true;
        }
        status = APP_FUNC_NULL;
      }break;

      case APP_JOINT_VEL:{
        ensure_cur(robot);
        traj_active = false;
        for(uint8_t j = 0; j < 6; j++) vel[j] = (int16_t)MERGE_HL(packet.buffer[1 + 2 * j], packet.buffer[2 * j]);
        vel_until = millis() + VEL_TIMEOUT_MS;
        status = APP_FUNC_NULL;
      }break;

      case APP_MOTION_STOP:{
        traj_active = false;
        vel_until = 0;
        status = APP_FUNC_NULL;
      }break;

      case APP_DISTANCE_READ:{
        uint16_t mm = distance_mm();
        send_data[0] = APP_DISTANCE_READ;
        send_data[1] = mm & 0xFF;
        send_data[2] = (mm >> 8) & 0xFF;
        packet_transmit(send_data, 3);
        memset(send_data, 0, sizeof(send_data));
        status = APP_FUNC_NULL;
      }break;

      case APP_ACTION_DOWNLOAD:{
          packet.action_group_index = packet.buffer[0];
          packet.action_frame_sum = packet.buffer[1];
          packet.action_frame_index = packet.buffer[2];
          if(robot->action_group_save(packet.action_group_index, packet.action_frame_sum, 
                                      packet.action_frame_index, packet.buffer + 3,ACTION_FRAME_SIZE)>0)
          {
            // If the action group is downloaded successfully (若动作组下载成功)
            buzzer->blink(1500 , 100 , 50 , 1);
          }
          delay(10);
          uint8_t cmd[1] = {APP_ACTION_DOWNLOAD};
          packet_transmit(cmd, 1);
          status = APP_FUNC_NULL;
      }break;

      default:
          status = APP_FUNC_NULL;
          break;
  }
}
