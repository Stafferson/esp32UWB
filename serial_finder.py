import serial.tools.list_ports
import time


def monitor_com_ports():
    last_ports = []

    print("Monitoring COM ports... (Press Ctrl+C to stop)")

    try:
        while True:
            # Get a list of all current ports
            current_ports = [port.device for port in serial.tools.list_ports.comports()]

            # Sort to ensure comparison is consistent
            current_ports.sort()

            # Only display if the list of ports has changed
            if current_ports != last_ports:
                if not current_ports:
                    print("No COM ports detected.")
                else:
                    print(f"Active Ports: {', '.join(current_ports)}")

                last_ports = current_ports

            # Wait for 0.2 seconds
            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\nMonitoring stopped.")


if __name__ == "__main__":
    monitor_com_ports()