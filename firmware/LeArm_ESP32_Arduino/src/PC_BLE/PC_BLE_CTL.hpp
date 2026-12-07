#ifndef __PC_BLE_CTL_HPP_
#define __PC_BLE_CTL_HPP_

#include "./../../Robot_arm.hpp"

#define LEARM_VERSION 0x01

#define APP_PACKET_HEADER                  0x55  /* Communication protocol frame header (通信协议帧头) */
#define APP_TX_DATA_LENGTH                   2  /* Data length from sender excluding frame header (除去帧头的发送端数据长度) */
#define MAX_PACKET_LENGTH					260  /* was 64; len byte allows 253 data bytes */

typedef enum
{
	PACKET_HEADER_1 = 0,
	PACKET_HEADER_2,
	PACKET_DATA_LENGTH,
	PACKET_FUNCTION,
	PACKET_DATA
}PacketAnalysisStatus;

typedef enum
{
	APP_VERSION_QUERY = 1, //Firmware query (固件查询)
	APP_SERVO_OFFSET_READ, //Read servo offset (舵机偏差读取)
	APP_MULT_SERVO_MOVE, //Control single/multiple servo pulse width (控制单/多个舵机脉宽)
	APP_COORDINATE_SET, //Coordinate control (坐标控制)

	APP_ACTION_GROUP_RUN = 6, //Run action group (动作组运行)
	APP_FULL_ACTION_STOP, //Stop running action group (停止正在运行的动作组)
	APP_FULL_ACTION_ERASE, //Erase action group downloaded to control board (将下载到控制板的动作组擦除)
	APP_CHASSIS_CONTROL,// Chassis control (底盘控制)
	APP_SERVO_OFFSET_SET, //Set servo offset (舵机偏差设置)
	APP_SERVO_OFFSET_DOWNLOAD,//Download servo offset (舵机偏差下载)
	APP_SERVOS_RESET, //Reset pose (复位位姿)
	APP_SERVOS_READ, //Read servo angle (读取舵机角度)
	APP_SERVOS_TORQUE, //count [id on] -- servo torque on/off
	APP_TRAJ_CLEAR,    //start a new trajectory from the current positions
	APP_TRAJ_APPEND,   //count [dt_ms(u16) pos1..pos6(u16)] -- add waypoints
	APP_TRAJ_START,    //run the loaded trajectory (interpolated on board at 50 Hz)
	APP_JOINT_VEL,     //vel1..vel6 (i16, units/s) -- stops 300 ms after the last one
	APP_MOTION_STOP,   //stop trajectory / velocity motion where it is
	APP_DISTANCE_READ, //ultrasonic distance (mm, u16) from the I2C sensor; 0xFFFF if it doesn't answer
	
	APP_ACTION_DOWNLOAD = 25, //Download action group (动作组下载)
	APP_FUNC_NULL
}AppFunctionStatus;


#pragma pack(1)
typedef struct
{
	uint8_t action_frame_sum;
	uint8_t action_frame_index;
	uint8_t action_group_index;
	uint16_t running_times;
	
	uint8_t packet_header[2];
	uint8_t data_len;
	uint8_t cmd;
	uint8_t buffer[MAX_PACKET_LENGTH - 4];
}PacketObjectTypeDef;
#pragma pack()

#define TRAJ_MAX_POINTS   128
#define MOTION_TICK_MS    20
#define VEL_TIMEOUT_MS    300

class PC_BLE_CTL
{
private:
	/* On-board motion: positions in servo units (index = servo id - 1) */
	float cur[6];
	bool cur_valid;
	uint32_t traj_t[TRAJ_MAX_POINTS];       /* cumulative ms from start */
	int16_t traj_p[TRAJ_MAX_POINTS][6];
	uint16_t traj_n;
	bool traj_active;
	uint32_t traj_start_ms;
	int16_t vel[6];
	uint32_t vel_until;
	uint32_t last_tick;
	void ensure_cur(LeArm_t* robot);
	void send_cur(LeArm_t* robot);
	void motion_tick(LeArm_t* robot);

	uint8_t set_id;
	uint8_t servos_count;
	uint16_t set_duty;
	uint16_t running_time;

	bool unpack_successful;
    PacketObjectTypeDef tmp_packet;
    PacketObjectTypeDef packet;
	PacketAnalysisStatus packet_status;
	AppFunctionStatus status;

	struct{
		float x;
		float y;
		float z;
		int8_t pitch;
	}pose;

	void unpack(void);
	void packet_transmit(uint8_t* data, uint8_t len);
	uint8_t transmit_data(const uint8_t* pdata, uint16_t size);


public:
	void init(int pc_ble_flag);
	void PC_BLE_Task(LeArm_t* robot,Led_t* led,Buzzer_t* buzzer);
};


#endif //__PC_BLE_CTL_HPP_
